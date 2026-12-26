// Targeted Metal and C++ verification for Muse-Glimmer-1.5 (phase 1
// --language-only text + DFlash-2):
// - config and draft inspection (ModelDescriptor.mm) against the official
//   Muse-Glimmer-1.5-30B-assistant draft config and GGUF-derived config;
// - custom-epsilon RMS normalization kernels (1e-5 unweighted/weighted Plain
//   and Table16 vs addReferencePreparation, 1e-8 post-residual distinct and
//   aliased) on M4-class Metal GPUs against fp64 CPU references;
// - scaled logit finish (0.196116135 scale + 20.0 tanh softcap, plus unscaled);
// - {32 query, 2 KV, 128 dim} gated PagedAttention (1e-5 Q/K norm, 64 rotary
//   pairs RoPE + SWA-2047 with poisoned early pages, NoPE + tree verify decode
//   + addPathCommit) in int8 and bf16 KV formats;
// - synthetic MuseGlimmer GGUF packing (quantizedInterleavedHeads of attn_q +
//   attn_gate), weight loading, and end-to-end 4-layer prefill + decode
//   against an fp64 forward reference.
//
//   muse-glimmer METALLIB

#include "GgufFixtures.hpp"
#include "LinearInputReference.hpp"
#include "LinearNumerics.hpp"
#include "NormReference.hpp"
#include "TestAdmission.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestCheckpoint.hpp"
#include "TestDrafts.hpp"
#include "TestFamilies.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/Types.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/Bfloat16.hpp"
#include "model/GgufImage.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/ModelFactory.hpp"
#include "model/MuseGlimmer.hpp"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/Linear.hpp"
#include "ops/LogitFinish.hpp"
#include "ops/Normalization.hpp"
#include "ops/PageStorage.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/RoPE.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace splash;
namespace test_gguf = splash::test::gguf;
using test::admitAll;
using test::bf16ToFloat;
using test::floatToBf16;
using test::int8Block;
using test::int8Code;
using test::require;
using test::sharedBuffer;
using test::ulpBf16;

constexpr float kTargetRmsEps = 1e-5F;
constexpr float kPostNormEps = 1e-8F;
constexpr float kMuseLogitScale = 0.196116135F;
constexpr float kMuseLogitSoftcap = 20.0F;
constexpr uint32_t kMuseHidden = 6656;

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }

template <class T> metal::MetalBuffer upload(metal::MetalBackend &backend, const std::vector<T> &values) {
  metal::MetalBuffer buffer = sharedBuffer(backend, std::max<uint64_t>(values.size() * sizeof(T), 16));
  if (!values.empty()) std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
  return buffer;
}

template <class T> const T *ptr(const metal::MetalBuffer &buffer) { return static_cast<const T *>(buffer.contents()); }
template <class T> T *mutPtr(const metal::MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

void runGraph(metal::MetalBackend &backend, const metal::CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

std::vector<uint16_t> randomBf16(std::mt19937 &rng, size_t count, float stddev) {
  std::normal_distribution<float> dist(0.0F, stddev);
  std::vector<uint16_t> out(count);
  for (uint16_t &v : out) v = floatToBf16(dist(rng));
  return out;
}

std::vector<double> rmsNormRow(const uint16_t *row, const double *weight, uint32_t size, double epsilon) {
  double sumSq = 0.0;
  for (uint32_t i = 0; i < size; ++i) {
    const double x = bf16ToFloat(row[i]);
    sumSq += x * x;
  }
  const double inv = 1.0 / std::sqrt(sumSq / size + epsilon);
  std::vector<double> out(size);
  for (uint32_t i = 0; i < size; ++i) {
    const double x = bf16ToFloat(row[i]) * inv;
    out[i] = weight ? x * weight[i] : x;
  }
  return out;
}

bool closeBf16(uint16_t gotBits, double exact, double floor) {
  const float want = bf16ToFloat(floatToBf16(static_cast<float>(exact)));
  const float got = bf16ToFloat(gotBits);
  return std::isfinite(got) && std::fabs(got - want) <= 2.0 * ulpBf16(want) + floor;
}

// 1. Official Muse-Glimmer-1.5 config + DFlash-2 draft inspection.
void testConfigInspection() {
  constexpr model::MuseGlimmerLayout layout;
  require(layout.layers == 52, "Muse-Glimmer-1.5 has 52 layers");
  require(layout.hiddenSize == kMuseHidden, "Muse-Glimmer-1.5 hiddenSize is 6656");
  require(layout.intermediateSize == 19968, "Muse-Glimmer-1.5 intermediateSize is 19968");
  require(layout.attentionWidth == 32u * 128u && layout.attentionKvHeads == 2 && layout.attentionHeadDimension == 128,
          "Muse-Glimmer-1.5 attention geometry is 32Q / 2KV / 128");
  const auto kv = layout.kvLayout();
  require(kv.windowTokens == 2047 && kv.windowedLayers == 0x7777777777777ULL,
          "Muse-Glimmer-1.5 sliding window 2047 pattern is 3:1 across 52 layers");
  require(layout.unweightedEmbeddingNorm && std::fabs(layout.rmsEpsilon - 1e-5) < 1e-12 &&
              std::fabs(layout.postNormEpsilon - 1e-8) < 1e-15,
          "Muse-Glimmer-1.5 norm epsilons mismatch");
  require(std::fabs(layout.logitScale - kMuseLogitScale) < 1e-7F && layout.logitSoftcap == 20.0F &&
              !layout.draftUsesTargetSoftcap,
          "Muse-Glimmer-1.5 logit scaling/softcap mismatch");

  const test::TemporaryDirectory dir("muse-glimmer-config");
  const std::filesystem::path targetConfig = dir.path() / "config.json";
  const std::filesystem::path draftConfig = dir.path() / "draft.json";

  // Target config shaped like install/gguf.py's muse_glimmer_text_config output.
  std::string layerTypes;
  for (uint32_t i = 0; i < 52; ++i) {
    if (i) layerTypes += ',';
    layerTypes += (i % 4 == 3) ? R"("full_attention")" : R"("sliding_attention")";
  }
  const std::string targetJson = std::string(R"({"model_type":"muse_glimmer","text_config":{"model_type":)") +
                                 R"("muse_glimmer_text","hidden_size":6656,"intermediate_size":19968,)" +
                                 R"("num_hidden_layers":52,"num_attention_heads":32,"num_key_value_heads":2,)" +
                                 R"("head_dim":128,"sliding_window":2048,"max_position_embeddings":1048576,)" +
                                 R"("vocab_size":202048,"rms_norm_eps":1e-05,"eos_token_id":[200001,200008],)" +
                                 R"("output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0,)" +
                                 R"("rope_parameters":{"rope_theta":500000.0},"layer_types":[)" + layerTypes + "]}}";

  // Exact official meta-models/Muse-Glimmer-1.5-30B-assistant/config.json.
  constexpr std::string_view kOfficialDraftJson = R"({
    "architectures": ["DFlash2DraftModel"],
    "model_type": "qwen3",
    "hidden_size": 6656,
    "intermediate_size": 19968,
    "num_hidden_layers": 5,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    "vocab_size": 202048,
    "max_position_embeddings": 1048576,
    "hidden_act": "silu",
    "attention_bias": false,
    "tie_word_embeddings": false,
    "is_causal": false,
    "num_target_layers": 52,
    "dflash_config": {
      "block_size": 16,
      "mask_token_id": 201818,
      "target_layer_ids": [1, 13, 25, 37, 49],
      "conv_kernel_size": 2,
      "conv_group_size": 16,
      "selector_rank": 256,
      "selector_top_k": 16
    },
    "sliding_window": 2048,
    "use_sliding_window": true,
    "max_window_layers": 5,
    "layer_types": [
      "sliding_attention",
      "sliding_attention",
      "sliding_attention",
      "sliding_attention",
      "sliding_attention"
    ],
    "use_cache": false
  })";

  test::writeFile(targetConfig, targetJson);
  test::writeFile(draftConfig, kOfficialDraftJson);

  // Header-only 52-layer GGUF directory (as the installer copies before download).
  const std::filesystem::path headerDir = dir.path() / "headers";
  std::filesystem::create_directories(headerDir);
  std::vector<bool> headerSliding(52);
  for (uint32_t l = 0; l < 52; ++l) headerSliding[l] = (l % 4 != 3);
  std::vector<test_gguf::Key> headerKeys{
      test_gguf::stringKey("general.architecture", "muse-glimmer"),
      test_gguf::uint32Key("muse-glimmer.block_count", 52),
      test_gguf::uint32Key("muse-glimmer.embedding_length", 6656),
      test_gguf::uint32Key("muse-glimmer.feed_forward_length", 19968),
      test_gguf::uint32Key("muse-glimmer.attention.head_count", 32),
      test_gguf::uint32Key("muse-glimmer.attention.head_count_kv", 2),
      test_gguf::uint32Key("muse-glimmer.attention.key_length", 128),
      test_gguf::uint32Key("muse-glimmer.attention.value_length", 128),
      test_gguf::float32Key("muse-glimmer.attention.layer_norm_rms_epsilon", kTargetRmsEps),
      test_gguf::uint32Key("muse-glimmer.attention.sliding_window", 2048),
      test_gguf::float32Key("muse-glimmer.rope.freq_base", 500000.0F),
      test_gguf::float32Key("muse-glimmer.final_logit_softcapping", kMuseLogitSoftcap),
      test_gguf::float32Key("muse-glimmer.logit_scale", kMuseLogitScale),
      test_gguf::boolArrayKey("muse-glimmer.attention.sliding_window_pattern", headerSliding),
  };
  std::vector<test_gguf::Tensor> headerTensors{
      {"token_embd.weight", {6656, 202048}, gguf_fixtures::kQ8_0, {}},
      {"output_norm.weight", {6656}, model::ggml::kF32, {}},
      {"output.weight", {6656, 202048}, gguf_fixtures::kQ8_0, {}},
  };
  for (uint32_t l = 0; l < 52; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    headerTensors.push_back({p + "attn_norm.weight", {6656}, model::ggml::kF32, {}});
    headerTensors.push_back({p + "attn_q_norm.weight", {128}, model::ggml::kF32, {}});
    headerTensors.push_back({p + "attn_k_norm.weight", {128}, model::ggml::kF32, {}});
    headerTensors.push_back({p + "post_attention_norm.weight", {6656}, model::ggml::kF32, {}});
    headerTensors.push_back({p + "ffn_norm.weight", {6656}, model::ggml::kF32, {}});
    headerTensors.push_back({p + "post_ffw_norm.weight", {6656}, model::ggml::kF32, {}});
    headerTensors.push_back({p + "attn_q.weight", {6656, 4096}, gguf_fixtures::kQ4_K, {}});
    headerTensors.push_back({p + "attn_gate.weight", {6656, 4096}, gguf_fixtures::kQ4_K, {}});
    headerTensors.push_back({p + "attn_k.weight", {6656, 256}, gguf_fixtures::kQ4_K, {}});
    headerTensors.push_back({p + "attn_v.weight", {6656, 256}, gguf_fixtures::kQ4_K, {}});
    headerTensors.push_back({p + "attn_output.weight", {4096, 6656}, gguf_fixtures::kQ4_K, {}});
    headerTensors.push_back({p + "ffn_gate.weight", {6656, 19968}, gguf_fixtures::kQ4_K, {}});
    headerTensors.push_back({p + "ffn_up.weight", {6656, 19968}, gguf_fixtures::kQ4_K, {}});
    headerTensors.push_back({p + "ffn_down.weight", {19968, 6656}, gguf_fixtures::kQ4_K, {}});
  }
  test::writeFile(headerDir / "model.gguf", test_gguf::file(headerKeys, headerTensors));

  const std::string_view family =
      model::inspectSourceConfiguration("gguf", "none", targetConfig, headerDir, draftConfig);
  require(family == "Muse-Glimmer-1.5", "inspectSourceConfiguration did not return Muse-Glimmer-1.5");

  // Also check GGUF real() shortest-decimal output_multiplier (0.19611613).
  std::string ggufMultTarget = targetJson;
  ggufMultTarget.replace(ggufMultTarget.find("0.19611613513818404"), 19, "0.19611613");
  const std::filesystem::path ggufMultConfig = dir.path() / "gguf-mult.json";
  test::writeFile(ggufMultConfig, ggufMultTarget);
  require(model::inspectSourceConfiguration("gguf", "none", ggufMultConfig, headerDir, draftConfig) ==
              "Muse-Glimmer-1.5",
          "inspectSourceConfiguration rejected GGUF shortest float32 output_multiplier");

  // Wrong sliding window or missing full attention in pattern must be rejected.
  std::string badTarget = targetJson;
  badTarget.replace(badTarget.find("2048"), 4, "1024");
  const std::filesystem::path badConfig = dir.path() / "bad.json";
  test::writeFile(badConfig, badTarget);
  test::rejects([&] { static_cast<void>(model::inspectSourceConfiguration("gguf", "none", badConfig, headerDir, draftConfig)); },
                "sliding_window", "wrong sliding_window must be rejected");
  std::cout << "muse-glimmer config inspection PASS\n";
}

// 2. Normalization kernels with 1e-5f and 1e-8f epsilons.
void testNormalization(metal::MetalBackend &backend) {
  std::mt19937 rng(20261219);
  const auto weights = test::makeNormWeights(backend, kMuseHidden, true, [](uint32_t i) {
    return 0.75F + 0.5F * std::sin(float(i) * 0.037F);
  });
  std::vector<double> weightsF64(kMuseHidden);
  for (uint32_t i = 0; i < kMuseHidden; ++i) weightsF64[i] = ptr<float>(weights.buffer)[i];

  // BF16 draft norms must fall back to plain output for custom epsilon.
  {
    const auto bf = test::makeNormWeights(backend, kMuseHidden, false, [](uint32_t) { return 1.0F; });
    const auto input = upload(backend, randomBf16(rng, kMuseHidden, 0.003F));
    const auto plain = sharedBuffer(backend, kMuseHidden * 2);
    const auto fallback = sharedBuffer(backend, kMuseHidden * 2);
    metal::CommandGraph graph;
    ops::Normalization::addRms(graph, input, bf, plain, kMuseHidden, 1, {}, ops::LinearInput::Plain, kTargetRmsEps);
    ops::Normalization::addRms(graph, input, bf, fallback, kMuseHidden, 1, {}, ops::LinearInput::Table16, kTargetRmsEps);
    runGraph(backend, graph);
    require(std::memcmp(plain.contents(), fallback.contents(), kMuseHidden * 2) == 0, "BF16 epsilon fallback");
  }

  // Unweighted 1e-5 RMS norm (prefill embedding norm), including small magnitude rows (~3e-3)
  // where 1e-5 vs 1e-6 differs by >2x.
  for (const uint32_t rows : {1u, 17u, 129u}) {
    std::vector<uint16_t> inputBits = randomBf16(rng, size_t(rows) * kMuseHidden, 0.5F);
    for (uint32_t c = 0; c < kMuseHidden; ++c) inputBits[c] = floatToBf16(0.003F * ((c & 1) ? 1.0F : -1.0F));
    const metal::MetalBuffer input = upload(backend, inputBits);
    const metal::MetalBuffer output = sharedBuffer(backend, size_t(rows) * kMuseHidden * 2);

    metal::CommandGraph graph;
    ops::Normalization::addUnweightedRms(graph, input, output, kMuseHidden, rows, kTargetRmsEps);
    runGraph(backend, graph);

    for (uint32_t r = 0; r < rows; ++r) {
      const auto expected = rmsNormRow(inputBits.data() + size_t(r) * kMuseHidden, nullptr, kMuseHidden, kTargetRmsEps);
      const uint16_t *got = ptr<uint16_t>(output) + size_t(r) * kMuseHidden;
      for (uint32_t c = 0; c < kMuseHidden; ++c)
        require(closeBf16(got[c], expected[c], 1e-3), "unweighted RMS 1e-5 mismatch");
    }
  }

  // Weighted 1e-5 RMS norm (Plain & Table16 bit-for-bit vs addReferencePreparation).
  for (const uint32_t rows : {1u, 8u, 17u, 130u}) {
    const uint64_t tiledRows = uint64_t(ops::tableTiles(rows)) * GGUF_TABLE16_ROWS;
    std::vector<uint16_t> inputBits = randomBf16(rng, size_t(rows) * kMuseHidden, 0.6F);
    for (uint32_t c = 0; c < kMuseHidden; ++c) inputBits[c] = floatToBf16(0.0035F * std::cos(float(c) * 0.2F));
    const metal::MetalBuffer input = upload(backend, inputBits);
    const metal::MetalBuffer plainOut = sharedBuffer(backend, size_t(tiledRows) * kMuseHidden * 2);
    std::memset(plainOut.contents(), 0, size_t(tiledRows) * kMuseHidden * 2);

    metal::CommandGraph plainGraph;
    ops::Normalization::addRms(plainGraph, input, weights, plainOut, kMuseHidden, rows, {}, ops::LinearInput::Plain,
                               kTargetRmsEps);
    runGraph(backend, plainGraph);

    for (uint32_t r = 0; r < rows; ++r) {
      const auto expected =
          rmsNormRow(inputBits.data() + size_t(r) * kMuseHidden, weightsF64.data(), kMuseHidden, kTargetRmsEps);
      const uint16_t *got = ptr<uint16_t>(plainOut) + size_t(r) * kMuseHidden;
      for (uint32_t c = 0; c < kMuseHidden; ++c)
        require(closeBf16(got[c], expected[c], 1e-3), "weighted RMS 1e-5 mismatch");
    }

    if (rows <= 17u) {
      const uint64_t tableBytes = ops::tableBytes(kMuseHidden, tiledRows);
      const uint64_t sumBytes = ops::tableSumsBytes(ops::LinearInput::Table16, kMuseHidden, tiledRows);
      ops::LinearScratch fusedScratch{.input = sharedBuffer(backend, tableBytes),
                                      .sums = sharedBuffer(backend, sumBytes)};
      ops::LinearScratch refScratch{.input = sharedBuffer(backend, tableBytes), .sums = sharedBuffer(backend, sumBytes)};
      std::memset(fusedScratch.input.contents(), 0, tableBytes);
      std::memset(refScratch.input.contents(), 0, tableBytes);
      std::memset(fusedScratch.sums.contents(), 0, sumBytes);
      std::memset(refScratch.sums.contents(), 0, sumBytes);
      const metal::MetalBuffer fusedOut = sharedBuffer(backend, size_t(rows) * kMuseHidden * 2);

      metal::CommandGraph fusedGraph;
      ops::Normalization::addRms(fusedGraph, input, weights, fusedOut, kMuseHidden, rows, fusedScratch,
                                 ops::LinearInput::Table16, kTargetRmsEps);
      test::addReferencePreparation(fusedGraph, ops::LinearInput::Table16, plainOut, refScratch.input, refScratch.sums,
                                    kMuseHidden, ops::tableTiles(rows));
      runGraph(backend, fusedGraph);

      require(std::memcmp(fusedOut.contents(), plainOut.contents(), size_t(rows) * kMuseHidden * 2) == 0,
              "Table16 RMS 1e-5 normalized output differs from Plain");
      require(std::memcmp(fusedScratch.input.contents(), refScratch.input.contents(), tableBytes) == 0,
              "Table16 RMS 1e-5 table differs from reference preparation");
      const uint64_t checkSumBytes = ops::tableSumsBytes(ops::LinearInput::Table16, kMuseHidden, rows);
      if (std::memcmp(fusedScratch.sums.contents(), refScratch.sums.contents(), checkSumBytes) != 0) {
        const auto *a = ptr<float>(fusedScratch.sums);
        const auto *b = ptr<float>(refScratch.sums);
        for (uint64_t idx = 0; idx < checkSumBytes / 4; ++idx) {
          if (a[idx] != b[idx]) {
            throw std::runtime_error("Table16 RMS 1e-5 sums differ at rows=" + std::to_string(rows) +
                                     " idx=" + std::to_string(idx) + " fused=" + std::to_string(a[idx]) +
                                     " ref=" + std::to_string(b[idx]));
          }
        }
      }
    }
  }

  // Post-norm residual (1e-8f), both distinct output and aliased output==residual,
  // including ~1e-4 inputs where 1e-8 differs sharply from 1e-6.
  for (const bool aliased : {false, true}) {
    for (const uint32_t rows : {1u, 8u, 129u}) {
      std::vector<uint16_t> branchBits = randomBf16(rng, size_t(rows) * kMuseHidden, 0.4F);
      std::vector<uint16_t> resBits = randomBf16(rng, size_t(rows) * kMuseHidden, 0.5F);
      for (uint32_t c = 0; c < kMuseHidden; ++c) branchBits[c] = floatToBf16(0.00015F * ((c % 3 == 0) ? -1.0F : 1.0F));
      const metal::MetalBuffer branch = upload(backend, branchBits);
      const metal::MetalBuffer residual = upload(backend, resBits);
      const metal::MetalBuffer output =
          aliased ? residual : sharedBuffer(backend, size_t(rows) * kMuseHidden * 2);

      metal::CommandGraph graph;
      ops::Normalization::addPostResidualRms(graph, branch, weights, residual, output, kMuseHidden, rows, kPostNormEps);
      runGraph(backend, graph);

      for (uint32_t r = 0; r < rows; ++r) {
        const auto normed =
            rmsNormRow(branchBits.data() + size_t(r) * kMuseHidden, weightsF64.data(), kMuseHidden, kPostNormEps);
        const uint16_t *got = ptr<uint16_t>(output) + size_t(r) * kMuseHidden;
        const uint16_t *res = resBits.data() + size_t(r) * kMuseHidden;
        for (uint32_t c = 0; c < kMuseHidden; ++c) {
          const double expected = bf16ToFloat(res[c]) + normed[c];
          require(closeBf16(got[c], expected, 1e-3), "post-residual RMS 1e-8 mismatch");
        }
      }
    }
  }
  std::cout << "muse-glimmer normalization (1e-5 unweighted/plain/table16, 1e-8 post-residual) PASS\n";
}

// 3. Scaled + softcapped LogitFinish kernel.
void testLogitFinish(metal::MetalBackend &backend) {
  std::mt19937 rng(42);
  constexpr uint32_t kVocab = model::MuseGlimmerLayout{}.vocabularySize;
  for (const uint32_t rows : {1u, 9u}) {
    std::uniform_real_distribution<float> dist(-150.0F, 150.0F);
    std::vector<float> logitsHost(size_t(rows) * kVocab);
    for (float &x : logitsHost) x = dist(rng);

    const metal::MetalBuffer scaledBuf = upload(backend, logitsHost);
    const metal::MetalBuffer unscaledBuf = upload(backend, logitsHost);

    metal::CommandGraph graph;
    ops::LogitFinish::add(graph, scaledBuf, kVocab, rows,
                          ops::LogitFinishValues{kMuseLogitSoftcap, kVocab, kMuseLogitScale});
    ops::LogitFinish::add(graph, unscaledBuf, kVocab, rows, ops::LogitFinishValues{0.0F, kVocab, 1.0F});
    runGraph(backend, graph);

    const float *gotScaled = ptr<float>(scaledBuf);
    const float *gotUnscaled = ptr<float>(unscaledBuf);
    for (size_t i = 0; i < logitsHost.size(); ++i) {
      const double want = double(kMuseLogitSoftcap) * std::tanh((double(logitsHost[i]) * kMuseLogitScale) / kMuseLogitSoftcap);
      require(std::fabs(gotScaled[i] - want) <= 2e-5 * (1.0 + std::fabs(want)), "scaled logit_finish mismatch");
      require(gotUnscaled[i] == logitsHost[i], "unscaled draft logit_finish altered value");
    }
  }
  std::cout << "muse-glimmer logit finish (scale=0.196116135, softcap=20.0, unscaled) PASS\n";
}

// 4. {32 query, 2 KV, 128 dim} gated PagedAttention (SWA-2047 RoPE + Global NoPE + path commit).
void testPagedAttentionKv2(metal::MetalBackend &backend) {
  constexpr uint32_t kQueryHeads = 32, kKvHeads = 2, kGroup = 16, kDim = 128, kPairs = 64;
  constexpr uint32_t kPackedWidth = (kQueryHeads * 2 + 2 * kKvHeads) * kDim; // 8704
  std::mt19937 rng(777);

  const auto qNorm = test::makeNormWeights(backend, kDim, true, [](uint32_t d) { return 0.9F + 0.2F * std::sin(float(d) * 0.1F); });
  const auto kNorm = test::makeNormWeights(backend, kDim, true, [](uint32_t d) { return 0.85F + 0.25F * std::cos(float(d) * 0.13F); });
  std::vector<double> qNormW(kDim), kNormW(kDim), invFreq(kPairs);
  for (uint32_t d = 0; d < kDim; ++d) {
    qNormW[d] = ptr<float>(qNorm.buffer)[d];
    kNormW[d] = ptr<float>(kNorm.buffer)[d];
  }
  std::vector<float> invFreqF32(kPairs);
  for (uint32_t p = 0; p < kPairs; ++p) {
    invFreq[p] = std::pow(500000.0, -double(2 * p) / double(kDim));
    invFreqF32[p] = static_cast<float>(invFreq[p]);
  }
  const metal::MetalBuffer invFreqBuf = upload(backend, invFreqF32);

  const auto fillPackedRows = [&](uint32_t rows) {
    return randomBf16(rng, size_t(rows) * kPackedWidth, 0.7F);
  };
  const auto cpuCheck = [&](std::span<const uint16_t> allPacked, uint32_t totalTokens, uint32_t startRow,
                            uint32_t evalRows, const uint16_t *gotOut, kv::Format format,
                            ops::AttentionVariant variant, bool int8Queries,
                            const std::vector<std::optional<uint32_t>> *treeParents = nullptr) {
    // Prepare normalized + rotated K and V for all tokens [0..totalTokens), quantized if INT8.
    const auto indexPackedQ = [](uint32_t row, uint32_t qh, uint32_t d) {
      return size_t(row) * kPackedWidth + size_t(qh) * kDim + d;
    };
    const auto indexPackedK = [](uint32_t row, uint32_t kh, uint32_t d) {
      return size_t(row) * kPackedWidth + size_t(kQueryHeads) * kDim + size_t(kh) * kDim + d;
    };
    const auto indexPackedV = [](uint32_t row, uint32_t kh, uint32_t d) {
      return size_t(row) * kPackedWidth + (size_t(kQueryHeads) + kKvHeads) * kDim + size_t(kh) * kDim + d;
    };
    const auto indexPackedGate = [](uint32_t row, uint32_t qh, uint32_t d) {
      return size_t(row) * kPackedWidth + (size_t(kQueryHeads) + 2 * kKvHeads) * kDim + size_t(qh) * kDim + d;
    };

    const auto normAndRotate = [&](const uint16_t *src, const std::vector<double> &w, uint32_t pos, bool rotate) {
      auto normed = rmsNormRow(src, w.data(), kDim, kTargetRmsEps);
      if (rotate) {
        for (uint32_t p = 0; p < kPairs; ++p) {
          const double angle = double(pos) * invFreq[p];
          const double c = std::cos(angle), s = std::sin(angle);
          const double x0 = normed[p], x1 = normed[p + kPairs];
          normed[p] = x0 * c - x1 * s;
          normed[p + kPairs] = x0 * s + x1 * c;
        }
      }
      return normed;
    };

    std::vector<double> keys(size_t(totalTokens) * kKvHeads * kDim);
    std::vector<double> values(size_t(totalTokens) * kKvHeads * kDim);
    for (uint32_t t = 0; t < totalTokens; ++t) {
      const uint32_t pos = treeParents ? (t < startRow ? t : startRow + [&] {
        uint32_t depth = 0, cur = t - startRow;
        while (cur > 0 && (*treeParents)[cur] && *(*treeParents)[cur] != cur) {
          cur = *(*treeParents)[cur];
          ++depth;
        }
        return depth;
      }()) : t;
      for (uint32_t kh = 0; kh < kKvHeads; ++kh) {
        auto k = normAndRotate(&allPacked[indexPackedK(t, kh, 0)], kNormW, pos, variant.rotated);
        std::vector<double> v(kDim);
        for (uint32_t d = 0; d < kDim; ++d) v[d] = bf16ToFloat(allPacked[indexPackedV(t, kh, d)]);
        if (format == kv::Format::Int8) {
          float kMax = 0.0F, vMax = 0.0F;
          for (uint32_t d = 0; d < kDim; ++d) {
            kMax = std::max(kMax, std::fabs(float(k[d])));
            vMax = std::max(vMax, std::fabs(float(v[d])));
          }
          const auto kb = int8Block(kMax), vb = int8Block(vMax);
          for (uint32_t d = 0; d < kDim; ++d) {
            k[d] = double(int8Code(float(k[d]), kb)) * kb.scale;
            v[d] = double(int8Code(float(v[d]), vb)) * vb.scale;
          }
        }
        std::copy(k.begin(), k.end(), &keys[(size_t(t) * kKvHeads + kh) * kDim]);
        std::copy(v.begin(), v.end(), &values[(size_t(t) * kKvHeads + kh) * kDim]);
      }
    }

    const double qScale = 1.0 / std::sqrt(double(kDim));
    for (uint32_t r = 0; r < evalRows; ++r) {
      const uint32_t rowIdx = startRow + r;
      const uint32_t pos = treeParents ? startRow + [&] {
        uint32_t depth = 0, cur = r;
        while (cur > 0 && (*treeParents)[cur] && *(*treeParents)[cur] != cur) {
          cur = *(*treeParents)[cur];
          ++depth;
        }
        return depth;
      }() : rowIdx;

      std::vector<bool> attends(totalTokens, false);
      if (treeParents) {
        for (uint32_t h = 0; h < startRow; ++h) attends[h] = true;
        uint32_t cur = r;
        while (true) {
          attends[startRow + cur] = true;
          if (cur == 0 || !(*treeParents)[cur] || *(*treeParents)[cur] == cur) break;
          cur = *(*treeParents)[cur];
        }
      } else {
        const uint32_t first = variant.windowTokens && rowIdx > variant.windowTokens ? rowIdx - variant.windowTokens : 0;
        for (uint32_t k = first; k <= rowIdx; ++k) attends[k] = true;
      }

      for (uint32_t qh = 0; qh < kQueryHeads; ++qh) {
        const uint32_t kh = qh / kGroup;
        auto q = normAndRotate(&allPacked[indexPackedQ(rowIdx, qh, 0)], qNormW, pos, variant.rotated);
        if (int8Queries && format == kv::Format::Int8) {
          float qMax = 0.0F;
          for (double x : q) qMax = std::max(qMax, std::fabs(float(x)));
          const auto qb = int8Block(qMax);
          for (double &x : q) x = double(int8Code(float(x), qb)) * qb.scale;
        }
        std::vector<double> scores(totalTokens, -std::numeric_limits<double>::infinity());
        double maxScore = -std::numeric_limits<double>::infinity();
        for (uint32_t t = 0; t < totalTokens; ++t) {
          if (!attends[t]) continue;
          double dot = 0.0;
          const double *kPtr = &keys[(size_t(t) * kKvHeads + kh) * kDim];
          for (uint32_t d = 0; d < kDim; ++d) dot += q[d] * kPtr[d];
          scores[t] = dot * qScale;
          maxScore = std::max(maxScore, scores[t]);
        }
        double denom = 0.0;
        for (uint32_t t = 0; t < totalTokens; ++t) {
          if (!attends[t]) continue;
          scores[t] = std::exp(scores[t] - maxScore);
          denom += scores[t];
        }
        std::vector<double> acc(kDim, 0.0);
        double mass = 0.0;
        for (uint32_t t = 0; t < totalTokens; ++t) {
          if (!attends[t]) continue;
          const double w = scores[t] / denom;
          const double *vPtr = &values[(size_t(t) * kKvHeads + kh) * kDim];
          for (uint32_t d = 0; d < kDim; ++d) {
            acc[d] += w * vPtr[d];
            mass += w * std::fabs(vPtr[d]);
          }
        }
        for (uint32_t d = 0; d < kDim; ++d) {
          const double gate = sigmoid(bf16ToFloat(allPacked[indexPackedGate(rowIdx, qh, d)]));
          const double expected = acc[d] * gate;
          const uint16_t gotBits = gotOut[(size_t(r) * kQueryHeads + qh) * kDim + d];
          const double bound = (0.04 + 0.015 * (mass / kDim)) + 8.0 * ulpBf16(float(expected));
          require(std::isfinite(bf16ToFloat(gotBits)) && std::fabs(bf16ToFloat(gotBits) - expected) <= bound,
                  "kv2 gated attention mismatch at r=" + std::to_string(r) + " qh=" + std::to_string(qh) +
                      " d=" + std::to_string(d) + " rot=" + std::to_string(variant.rotated) +
                      " fmt=" + std::to_string(unsigned(format)) + " got=" + std::to_string(bf16ToFloat(gotBits)) +
                      " want=" + std::to_string(expected) + " bound=" + std::to_string(bound));
        }
      }
    }
  };

  for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
    // A: SWA (w2047, rotated, >2048 tokens) with poisoned page 0.
    {
      const kv::Layout layout{.attentionLayers = 2,
                              .kvHeads = kKvHeads,
                              .headDimension = kDim,
                              .format = format,
                              .valuesTokenMajor = false,
                              .windowTokens = 2047,
                              .windowedLayers = 2ULL}; // layer 0 global, layer 1 windowed
      const uint32_t extent = layout.minimumExtentPages();
      const uint32_t pagesNeeded = 70; // 2240 tokens
      const uint32_t pageCount = ((pagesNeeded + extent - 1) / extent) * extent;
      kv::PageStorage storage(backend, admitAll, layout, pageCount, extent);
      for (uint32_t e = 0; e < pageCount / extent; ++e) require(bool(storage.allocateExtent(e)), "alloc kv extent");
      std::vector<uint32_t> pages(pagesNeeded);
      std::iota(pages.begin(), pages.end(), 0u);
      const metal::MetalBuffer pageTable = sharedBuffer(backend, pages.size() * sizeof(uint64_t));
      storage.writeEntries(pages, 0, pageTable);

      constexpr uint32_t kChunk1 = 2080, kChunk2 = 32, kTotal = kChunk1 + kChunk2;
      const auto allPacked = fillPackedRows(kTotal);
      const auto runChunk = [&](uint32_t first, uint32_t rows, bool int8Queries) {
        const auto params = ops::PagedAttention::chunkParams(first, rows, rows, pagesNeeded);
        const auto attnCal = test::attentionRow(int8Queries ? 1u : ops::kNever);
        const auto plan = ops::PagedAttention::plan(
            std::span(&params, 1), kQueryHeads, layout, attnCal, ops::Int8Activations::On,
            ops::PagedAttention::workspace(ops::kAttentionSequenceSplits, kQueryHeads, layout),
            {.rotated = true, .windowTokens = 2047});
        const metal::MetalBuffer packedBuf =
            upload(backend, std::vector<uint16_t>(allPacked.begin() + size_t(first) * kPackedWidth,
                                                  allPacked.begin() + size_t(first + rows) * kPackedWidth));
        const metal::MetalBuffer queriesBuf = sharedBuffer(backend, size_t(rows) * kQueryHeads * kDim * 2);
        const metal::MetalBuffer outBuf = sharedBuffer(backend, size_t(rows) * kQueryHeads * kDim * 2);
        const metal::MetalBuffer partials = sharedBuffer(backend, plan.workspace().partialsBytes);
        const metal::MetalBuffer stats = sharedBuffer(backend, plan.workspace().statisticsBytes);
        const metal::MetalBuffer laneBuf = upload(backend, std::vector<ops::LaneRows>{{0, rows}});
        std::vector<uint32_t> posHost(size_t(rows) * 3);
        for (uint32_t r = 0; r < rows; ++r) {
          posHost[size_t(r) * 3 + 0] = first + r;
          posHost[size_t(r) * 3 + 1] = first + r;
          posHost[size_t(r) * 3 + 2] = first + r;
        }
        const metal::MetalBuffer posBuf = upload(backend, posHost);
        const metal::MetalBuffer cosBuf = sharedBuffer(backend, size_t(rows) * kPairs * 4);
        const metal::MetalBuffer sinBuf = sharedBuffer(backend, size_t(rows) * kPairs * 4);
        const metal::MetalBuffer dummy = sharedBuffer(backend, 16);

        metal::CommandGraph g;
        ops::RoPE::addTables(g, posBuf, dummy, invFreqBuf, dummy, cosBuf, sinBuf, dummy, dummy, {rows, 0, 1.0F}, rows,
                             kPairs);
        const ops::AttentionRows attRows{laneBuf, rows, {}};
        ops::PagedAttention::addProjection(g, packedBuf, qNorm, kNorm, cosBuf, sinBuf, queriesBuf,
                                           storage.layers()[1], std::span(&pageTable, 1), std::span(&params, 1),
                                           attRows, kQueryHeads, layout, {.rotated = true, .windowTokens = 2047});
        const ops::AttentionHistory history{storage.layers()[1], pageTable};
        static_cast<void>(ops::PagedAttention::addAttention(g, plan, queriesBuf, partials, stats,
                                                            std::span(&params, 1), std::span(&history, 1), attRows,
                                                            ops::AttentionOutputRows{packedBuf, outBuf}));
        runGraph(backend, g);
        return outBuf;
      };

      // Populate [0..2080) in chunks <= 1024 tokens, poison page 0 (tokens 0..31), then run [2080..2112).
      // Populate [0..2080) in chunks <= 1024 tokens, poison page 0 (tokens 0..31), then run [2080..2112).
      static_cast<void>(runChunk(0, 1024, false));
      static_cast<void>(runChunk(1024, 1024, false));
      static_cast<void>(runChunk(2048, 32, false));
      for (const auto &span : storage.layerSpans(0, 1)) std::memset(span.data(), 0xff, span.size());
      const metal::MetalBuffer out2 = runChunk(kChunk1, kChunk2, format == kv::Format::Int8);
      cpuCheck(allPacked, kTotal, kChunk1, kChunk2, ptr<uint16_t>(out2), format,
               {.rotated = true, .windowTokens = 2047}, format == kv::Format::Int8);
    }

    // B: Global NoPE multi-lane decode tree + addPathCommit.
    {
      const kv::Layout layout{.attentionLayers = 1,
                              .kvHeads = kKvHeads,
                              .headDimension = kDim,
                              .format = format,
                              .valuesTokenMajor = false};
      const uint32_t extent = layout.minimumExtentPages();
      const uint32_t pagesPerLane = 4; // 128 slots -> enough for 65 history + 8 draft rows
      const uint32_t pageCount = ((2 * pagesPerLane + extent - 1) / extent) * extent;
      kv::PageStorage storage(backend, admitAll, layout, pageCount, extent);
      for (uint32_t e = 0; e < pageCount / extent; ++e) require(bool(storage.allocateExtent(e)), "alloc kv extent");
      std::array<metal::MetalBuffer, 2> tables{sharedBuffer(backend, pagesPerLane * sizeof(uint64_t)),
                                               sharedBuffer(backend, pagesPerLane * sizeof(uint64_t))};
      std::vector<uint32_t> p0(pagesPerLane), p1(pagesPerLane);
      std::iota(p0.begin(), p0.end(), 0u);
      std::iota(p1.begin(), p1.end(), pagesPerLane);
      storage.writeEntries(p0, 0, tables[0]);
      storage.writeEntries(p1, 0, tables[1]);

      constexpr uint32_t kHist0 = 65, kHist1 = 71, kTreeRows = 8;
      const auto p0Packed = fillPackedRows(kHist0 + kTreeRows);
      const auto p1Packed = fillPackedRows(kHist1 + kTreeRows);
      const auto prefillLane = [&](uint32_t lane, std::span<const uint16_t> packed, uint32_t hist) {
        const uint32_t stride = ((hist + kv::kPageTokens - 1) / kv::kPageTokens) * kv::kPageTokens;
        const auto params = ops::PagedAttention::chunkParams(0, hist, stride, pagesPerLane);
        const metal::MetalBuffer pBuf = upload(backend, std::vector<uint16_t>(packed.begin(), packed.begin() + size_t(hist) * kPackedWidth));
        const metal::MetalBuffer qBuf = sharedBuffer(backend, size_t(stride) * kQueryHeads * kDim * 2);
        const metal::MetalBuffer lBuf = upload(backend, std::vector<ops::LaneRows>{{0, hist}});
        metal::CommandGraph g;
        ops::PagedAttention::addProjection(g, pBuf, qNorm, kNorm, {}, {}, qBuf, storage.layers()[0],
                                           std::span(&tables[lane], 1), std::span(&params, 1), {lBuf, hist, {}},
                                           kQueryHeads, layout, {.rotated = false, .windowTokens = 0});
        runGraph(backend, g);
      };
      prefillLane(0, p0Packed, kHist0);
      prefillLane(1, p1Packed, kHist1);

      // Non-chain tree for both lanes: 0 (root), 1->0, 2->1, 3->0, 4->3, 5->2, 6->4, 7->5.
      const std::vector<std::optional<uint32_t>> parents{std::nullopt, 0u, 1u, 0u, 3u, 2u, 4u, 5u};
      std::vector<SplashTreeRow> treeHost(2 * kTreeRows);
      std::vector<uint16_t> decodePacked(2 * kTreeRows * kPackedWidth);
      for (uint32_t lane = 0; lane < 2; ++lane) {
        const uint32_t hist = lane == 0 ? kHist0 : kHist1;
        const auto &src = lane == 0 ? p0Packed : p1Packed;
        std::memcpy(decodePacked.data() + size_t(lane) * kTreeRows * kPackedWidth, src.data() + size_t(hist) * kPackedWidth,
                    size_t(kTreeRows) * kPackedWidth * 2);
        for (uint32_t r = 0; r < kTreeRows; ++r) {
          uint32_t mask = 0, depth = 0, cur = r;
          while (true) {
            mask |= 1u << cur;
            if (!parents[cur]) break;
            cur = *parents[cur];
            ++depth;
          }
          treeHost[lane * kTreeRows + r] = SplashTreeRow{
              mask, parents[r] ? static_cast<uint16_t>(*parents[r]) : uint16_t(SPLASH_TREE_ROOT),
              static_cast<uint16_t>(depth)};
        }
      }

      constexpr uint32_t kTreeStride = kv::kPageTokens;
      std::array<kv::ChunkedPrefillParams, 2> seqs{
          ops::PagedAttention::chunkParams(kHist0, kTreeRows, kTreeStride, pagesPerLane),
          ops::PagedAttention::chunkParams(kHist1, kTreeRows, kTreeStride, pagesPerLane),
      };
      const auto plan = ops::PagedAttention::plan(
          seqs, kQueryHeads, layout, test::attentionRow(format == kv::Format::Int8 ? 1u : ops::kNever),
          ops::Int8Activations::On, ops::PagedAttention::workspace(2 * ops::kAttentionSequenceSplits, kQueryHeads, layout),
          {.rotated = false, .windowTokens = 0});
      const metal::MetalBuffer packedBuf = upload(backend, decodePacked);
      const metal::MetalBuffer qBuf = sharedBuffer(backend, 2 * size_t(kTreeStride) * kQueryHeads * kDim * 2);
      const metal::MetalBuffer outBuf = sharedBuffer(backend, 2 * size_t(kTreeRows) * kQueryHeads * kDim * 2);
      const metal::MetalBuffer partials = sharedBuffer(backend, plan.workspace().partialsBytes);
      const metal::MetalBuffer stats = sharedBuffer(backend, plan.workspace().statisticsBytes);
      const metal::MetalBuffer laneBuf = upload(backend, std::vector<ops::LaneRows>{{0, kTreeRows}, {kTreeRows, kTreeRows}});
      const metal::MetalBuffer treeBuf = upload(backend, treeHost);
      const metal::MetalBuffer pathsBuf = upload(backend, std::vector<uint32_t>{0b00100101u, 0b00001011u}); // {0,2,5} and {0,1,3}
      std::array<ops::AttentionHistory, 2> histories{{{storage.layers()[0], tables[0]}, {storage.layers()[0], tables[1]}}};
      const ops::AttentionRows attRows{laneBuf, 2 * kTreeRows, treeBuf};

      metal::CommandGraph g;
      ops::PagedAttention::addProjection(g, packedBuf, qNorm, kNorm, {}, {}, qBuf, storage.layers()[0], tables, seqs,
                                         attRows, kQueryHeads, layout, {.rotated = false, .windowTokens = 0});
      static_cast<void>(ops::PagedAttention::addAttention(g, plan, qBuf, partials, stats, seqs, histories, attRows,
                                                          ops::AttentionOutputRows{packedBuf, outBuf}));
      const std::array<uint32_t, 2> committed{kHist0, kHist1};
      ops::PagedAttention::addPathCommit(g, layout, layout.regions(kv::PageForm::Full), extent, tables, committed,
                                         kTreeRows, pathsBuf);
      runGraph(backend, g);

      cpuCheck(p0Packed, kHist0 + kTreeRows, kHist0, kTreeRows, ptr<uint16_t>(outBuf), format,
               {.rotated = false, .windowTokens = 0}, format == kv::Format::Int8, &parents);
      cpuCheck(p1Packed, kHist1 + kTreeRows, kHist1, kTreeRows,
               ptr<uint16_t>(outBuf) + size_t(kTreeRows) * kQueryHeads * kDim, format,
               {.rotated = false, .windowTokens = 0}, format == kv::Format::Int8, &parents);

      // Verify path commit copied slot (committed + 5) -> (committed + 2) for lane 0.
      const uint32_t srcSlot = kHist0 + 5, dstSlot = kHist0 + 2;
      const auto srcSpans = storage.layerSpans(p0[srcSlot / kv::kPageTokens], 0);
      const auto dstSpans = storage.layerSpans(p0[dstSlot / kv::kPageTokens], 0);
      const uint32_t srcPlace = srcSlot % kv::kPageTokens, dstPlace = dstSlot % kv::kPageTokens;
      for (uint32_t kh = 0; kh < kKvHeads; ++kh) {
        if (format == kv::Format::BFloat16) {
          for (uint32_t d = 0; d < kDim; ++d) {
            const uint64_t sOff = splash_kv_key_element(kh, srcPlace, d, kDim) * 2;
            const uint64_t dOff = splash_kv_key_element(kh, dstPlace, d, kDim) * 2;
            require(std::memcmp(srcSpans[SPLASH_KV_KEYS].data() + sOff, dstSpans[SPLASH_KV_KEYS].data() + dOff, 2) == 0,
                    "bf16 path commit key mismatch");
          }
        } else {
          const float sScale = *reinterpret_cast<const float *>(
              srcSpans[SPLASH_KV_KEY_SCALES].data() + splash_kv_scale_element(kh, srcPlace) * 4);
          const float dScale = *reinterpret_cast<const float *>(
              dstSpans[SPLASH_KV_KEY_SCALES].data() + splash_kv_scale_element(kh, dstPlace) * 4);
          require(sScale == dScale, "int8 path commit scale mismatch");
        }
      }
    }
  }
  std::cout << "muse-glimmer kv2 gated paged attention (int8/bf16, SWA-2047 RoPE, Global NoPE tree + path commit) PASS\n";
}

// 5. Synthetic tiny MuseGlimmer Q8_0 GGUF round-trip: packing, loading, and prefill vs fp64 reference.
struct TinyQ8Matrix {
  uint32_t rows = 0, cols = 0;
  std::vector<float> dequant; // [row * cols]
  test_gguf::Bytes bytes;
};

TinyQ8Matrix makeTinyQ8Matrix(std::mt19937 &rng, uint32_t rows, uint32_t cols, float scale) {
  require(cols % 32 == 0, "Q8_0 cols must divide by 32");
  TinyQ8Matrix m{rows, cols, std::vector<float>(size_t(rows) * cols), {}};
  std::normal_distribution<float> dist(0.0F, scale);
  const uint32_t blocksPerRow = cols / 32;
  m.bytes.resize(size_t(rows) * blocksPerRow * 34);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t b = 0; b < blocksPerRow; ++b) {
      std::array<float, 32> vals{};
      float amax = 0.0F;
      for (uint32_t i = 0; i < 32; ++i) {
        vals[i] = dist(rng);
        amax = std::max(amax, std::fabs(vals[i]));
      }
      const float dF32 = amax / 127.0F;
      const uint16_t dF16 = gguf_reference::f2h(dF32);
      const float d = gguf_reference::h2f(dF16);
      uint8_t *dst = m.bytes.data() + (size_t(r) * blocksPerRow + b) * 34;
      std::memcpy(dst, &dF16, 2);
      for (uint32_t i = 0; i < 32; ++i) {
        const int q = d > 0.0F ? std::clamp<int>(int(std::lround(vals[i] / d)), -127, 127) : 0;
        dst[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
        m.dequant[size_t(r) * cols + b * 32 + i] = float(q) * d;
      }
    }
  }
  return m;
}

std::pair<test_gguf::Tensor, std::vector<double>> makeF32Tensor(const std::string &name, std::vector<uint64_t> dims,
                                                                std::mt19937 &rng, float base, float spread) {
  uint64_t n = 1;
  for (uint64_t d : dims) n *= d;
  std::uniform_real_distribution<float> dist(base - spread, base + spread);
  test_gguf::Bytes raw(n * 4);
  std::vector<double> f64(n);
  for (uint64_t i = 0; i < n; ++i) {
    const float v = dist(rng);
    f64[i] = v;
    std::memcpy(raw.data() + i * 4, &v, 4);
  }
  return {{name, std::move(dims), model::ggml::kF32, std::move(raw)}, std::move(f64)};
}

void testSyntheticTargetGguf(metal::MetalBackend &backend, bool mixed = false) {
  model::MuseGlimmerLayout layout;
  layout.layers = 4;
  layout.hiddenSize = 256;
  layout.intermediateSize = 512;
  layout.attentionWidth = 4096; // 32 * 128 (uses compiled kv2_g16_d128 kernels)
  layout.attentionKvHeads = 2;
  layout.attentionHeadDimension = 128;
  layout.slidingLayers = 0b0111ULL; // layers 0,1,2 SWA RoPE; layer 3 Global NoPE
  layout.unrotatedLayers = 0b1000ULL;
  layout.vocabularySize = 256;
  layout.draftReadsLayerInputs = false;

  const std::array<uint32_t, 2> draftTargetLayers{0, 2};
  const model::DFlashDraftLayout draft =
      model::draftLayout(layout.hiddenSize, layout.vocabularySize, 1, 256, 500'000.0F, draftTargetLayers);

  std::mt19937 rng(9911);
  struct LayerHost {
    std::vector<double> attnNorm, qNorm, kNorm, postAttnNorm, ffnNorm, postFfnNorm;
    TinyQ8Matrix wq, wgate, wk, wv, wo, fgate, fup, fdown;
  };
  std::vector<LayerHost> layers(layout.layers);
  std::vector<test_gguf::Tensor> tensors;

  const uint32_t H = layout.hiddenSize;
  const uint32_t qWidth = layout.attentionWidth;
  const uint32_t kvWidth = layout.attentionKvHeads * layout.attentionHeadDimension;
  const uint32_t I = layout.intermediateSize;
  const uint32_t V = layout.vocabularySize;

  const TinyQ8Matrix tokEmbd = makeTinyQ8Matrix(rng, V, H, 0.2F);
  const auto [outNormTensor, outNorm] = makeF32Tensor("output_norm.weight", {H}, rng, 1.0F, 0.15F);
  const TinyQ8Matrix lmHead = makeTinyQ8Matrix(rng, V, H, 1.0F / std::sqrt(float(H)));
  tensors.push_back({"token_embd.weight", {H, V}, gguf_fixtures::kQ8_0, tokEmbd.bytes});
  tensors.push_back(outNormTensor);
  tensors.push_back({"output.weight", {H, V}, gguf_fixtures::kQ8_0, lmHead.bytes});

  for (uint32_t l = 0; l < layout.layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    auto &lw = layers[l];
    auto [anT, anV] = makeF32Tensor(p + "attn_norm.weight", {H}, rng, 1.0F, 0.15F);
    auto [qnT, qnV] = makeF32Tensor(p + "attn_q_norm.weight", {128}, rng, 1.0F, 0.15F);
    auto [knT, knV] = makeF32Tensor(p + "attn_k_norm.weight", {128}, rng, 1.0F, 0.15F);
    auto [panT, panV] = makeF32Tensor(p + "post_attention_norm.weight", {H}, rng, 0.5F, 0.1F);
    auto [fnT, fnV] = makeF32Tensor(p + "ffn_norm.weight", {H}, rng, 1.0F, 0.15F);
    auto [pfnT, pfnV] = makeF32Tensor(p + "post_ffw_norm.weight", {H}, rng, 0.5F, 0.1F);
    lw.attnNorm = std::move(anV);
    lw.qNorm = std::move(qnV);
    lw.kNorm = std::move(knV);
    lw.postAttnNorm = std::move(panV);
    lw.ffnNorm = std::move(fnV);
    lw.postFfnNorm = std::move(pfnV);

    const float s = 1.0F / std::sqrt(float(H));
    lw.wq = makeTinyQ8Matrix(rng, qWidth, H, s);
    lw.wgate = makeTinyQ8Matrix(rng, qWidth, H, s);
    lw.wk = makeTinyQ8Matrix(rng, kvWidth, H, s);
    lw.wv = makeTinyQ8Matrix(rng, kvWidth, H, s);
    lw.wo = makeTinyQ8Matrix(rng, H, qWidth, 1.0F / std::sqrt(float(qWidth)));
    lw.fgate = makeTinyQ8Matrix(rng, I, H, s);
    lw.fup = makeTinyQ8Matrix(rng, I, H, s);
    lw.fdown = makeTinyQ8Matrix(rng, H, I, 1.0F / std::sqrt(float(I)));

    tensors.push_back(std::move(anT));
    tensors.push_back(std::move(qnT));
    tensors.push_back(std::move(knT));
    tensors.push_back(std::move(panT));
    tensors.push_back(std::move(fnT));
    tensors.push_back(std::move(pfnT));
    tensors.push_back({p + "attn_q.weight", {H, qWidth}, gguf_fixtures::kQ8_0, lw.wq.bytes});
    if (mixed) {
      test_gguf::Bytes half(lw.wgate.dequant.size() * 2);
      for (size_t i = 0; i < lw.wgate.dequant.size(); ++i) {
        const uint16_t bits = gguf_reference::f2h(lw.wgate.dequant[i]);
        std::memcpy(half.data() + i * 2, &bits, 2);
        lw.wgate.dequant[i] = gguf_reference::h2f(bits);
      }
      tensors.push_back({p + "attn_gate.weight", {H, qWidth}, 1, std::move(half)});
    } else {
      tensors.push_back({p + "attn_gate.weight", {H, qWidth}, gguf_fixtures::kQ8_0, lw.wgate.bytes});
    }
    tensors.push_back({p + "attn_k.weight", {H, kvWidth}, gguf_fixtures::kQ8_0, lw.wk.bytes});
    tensors.push_back({p + "attn_v.weight", {H, kvWidth}, gguf_fixtures::kQ8_0, lw.wv.bytes});
    tensors.push_back({p + "attn_output.weight", {qWidth, H}, gguf_fixtures::kQ8_0, lw.wo.bytes});
    tensors.push_back({p + "ffn_gate.weight", {H, I}, gguf_fixtures::kQ8_0, lw.fgate.bytes});
    tensors.push_back({p + "ffn_up.weight", {H, I}, gguf_fixtures::kQ8_0, lw.fup.bytes});
    tensors.push_back({p + "ffn_down.weight", {I, H}, gguf_fixtures::kQ8_0, lw.fdown.bytes});
  }

  std::vector<test_gguf::Key> keys{
      test_gguf::stringKey("general.architecture", "muse-glimmer"),
      test_gguf::uint32Key("muse-glimmer.block_count", layout.layers),
      test_gguf::uint32Key("muse-glimmer.embedding_length", H),
      test_gguf::uint32Key("muse-glimmer.feed_forward_length", I),
      test_gguf::uint32Key("muse-glimmer.attention.head_count", 32),
      test_gguf::uint32Key("muse-glimmer.attention.head_count_kv", 2),
      test_gguf::uint32Key("muse-glimmer.attention.key_length", 128),
      test_gguf::uint32Key("muse-glimmer.attention.value_length", 128),
      test_gguf::float32Key("muse-glimmer.attention.layer_norm_rms_epsilon", kTargetRmsEps),
      test_gguf::uint32Key("muse-glimmer.attention.sliding_window", 2048),
      test_gguf::float32Key("muse-glimmer.rope.freq_base", 500000.0F),
      test_gguf::float32Key("muse-glimmer.final_logit_softcapping", kMuseLogitSoftcap),
      test_gguf::float32Key("muse-glimmer.logit_scale", kMuseLogitScale),
      test_gguf::boolArrayKey("muse-glimmer.attention.sliding_window_pattern", {true, true, true, false}),
  };

  const test::TemporaryDirectory root("muse-glimmer-gguf");
  std::filesystem::create_directories(root.path() / "target");
  const std::filesystem::path ggufPath = root.path() / "target" / "muse-glimmer-tiny.gguf";
  test::writeFile(ggufPath, test_gguf::file(keys, tensors));
  test::writeSyntheticShard(root.path() / "draft" / "model.safetensors", test::draftTensors(draft));

  // Each layer packs [attn_q, attn_k, attn_v, attn_gate] as 4 contiguous native-format tensors.
  model::WeightSource source(ggufPath);
  const model::GgufFile parsed(source);
  const auto images = model::gguf::planImages(parsed, "muse-glimmer", layout);
  uint32_t queryCount = 0, gateCount = 0;
  for (const auto &image : images) {
    for (const auto &repack : image.repacks) {
      if (repack.sources.empty()) continue;
      const auto &rows = repack.sources.front();
      const bool query = rows.name.ends_with(".attn_q.weight");
      const bool gate = rows.name.ends_with(".attn_gate.weight");
      if (!query && !gate) continue;
      require(repack.sources.size() == 1 && rows.rows == qWidth, "one whole native-format tensor per segment");
      require(rows.type == (gate && mixed ? 1u : gguf_fixtures::kQ8_0), "projection format preserved");
      queryCount += query;
      gateCount += gate;
    }
  }
  require(queryCount == layout.layers && gateCount == layout.layers, "all query/gate tensors packed");

  // Load model + run Runtime prefill and compare against fp64 reference forward pass.
  const auto descriptor = model::makeModelDescriptor("muse-glimmer-tiny", layout, draft,
                                                     ops::visionLayout(layout.visionTower, H),
                                                     model::TargetSource::Gguf, model::VisionSource::None);
  model::LoadedModel loaded = model::loadModel(backend, root.path(), descriptor);
  const ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
  engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                  engine::queryHostMemory, 0);
  engine::MemoryGovernor::Scope claim(governor, governor.ledger().open({.cls = engine::ClaimClass::Floor}));
  const auto kvLayout = loaded.targetKvLayout(kv::Format::BFloat16);
  const uint32_t extent = kvLayout.minimumExtentPages();
  const uint32_t pageCount = extent * kvLayout.blockPages();
  kv::PageStorage pages(backend, governor.allocationAdmission(), kvLayout, pageCount, extent);
  for (uint32_t e = 0; e < pageCount / extent; ++e) require(bool(pages.allocateExtent(e)), "alloc tiny kv");
  model::QwenStateStorage states(backend, governor.allocationAdmission(),
                                 loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
  model::Runtime runtime({backend, loaded, pages, states, operators});

  const std::vector<uint32_t> prompt{3, 17, 42, 105, 7, 250, 12, 88, 91, 14, 63, 200};
  const uint32_t T = static_cast<uint32_t>(prompt.size());
  engine::EngineRequest req{.id = 1, .prompt = prompt, .maxNewTokens = 2};
  runtime.beginColdRequest(req.modelView(), 0);
  std::vector<uint32_t> baseTable(extent);
  std::iota(baseTable.begin(), baseTable.end(), 0u);
  std::vector<std::vector<uint32_t>> windowTables(kvLayout.blockPages() - 1);
  for (size_t j = 0; j < windowTables.size(); ++j) {
    windowTables[j].resize(extent);
    std::iota(windowTables[j].begin(), windowTables[j].end(), static_cast<uint32_t>((j + 1) * extent));
  }
  BatchPlan prefillPlan{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
  prefillPlan.items.push_back({1, T, 0});
  ModelBatchItem item{.requestId = 1,
                      .logicalPosition = 0,
                      .tokenCount = T,
                      .pageTable = baseTable,
                      .pageTableRevision = 1,
                      .inputTokens = prompt,
                      .windowTables = windowTables};
  const auto stepResults = runtime.prefill(prefillPlan, std::span(&item, 1));
  require(stepResults.size() == 1 && stepResults[0].failure.empty(),
          "tiny MuseGlimmer prefill failed: " + (stepResults.empty() ? "" : stepResults[0].failure));
  const std::span<const float> gpuLogits = model::RuntimeInstrumentation::lastLogits(runtime, 0);
  const std::span<const uint16_t> gpuCaptured = model::RuntimeInstrumentation::lastCapturedRows(runtime, 0);
  require(gpuLogits.size() >= V, "missing lastLogits");

  // Compute independent fp64 CPU forward pass for all T rows.
  const auto matmul = [](std::span<const double> x, uint32_t rows, const TinyQ8Matrix &w) {
    std::vector<double> out(size_t(rows) * w.rows, 0.0);
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t n = 0; n < w.rows; ++n) {
        double acc = 0.0;
        for (uint32_t k = 0; k < w.cols; ++k) acc += x[size_t(r) * w.cols + k] * w.dequant[size_t(n) * w.cols + k];
        out[size_t(r) * w.rows + n] = acc;
      }
    return out;
  };
  const auto rms = [](const std::vector<double> &in, uint32_t rows, uint32_t dim, const double *w, double eps) {
    std::vector<double> out(in.size());
    for (uint32_t r = 0; r < rows; ++r) {
      double ss = 0.0;
      for (uint32_t d = 0; d < dim; ++d) ss += in[size_t(r) * dim + d] * in[size_t(r) * dim + d];
      const double inv = 1.0 / std::sqrt(ss / dim + eps);
      for (uint32_t d = 0; d < dim; ++d) out[size_t(r) * dim + d] = in[size_t(r) * dim + d] * inv * (w ? w[d] : 1.0);
    }
    return out;
  };

  std::vector<double> hidden(size_t(T) * H);
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t d = 0; d < H; ++d) hidden[size_t(t) * H + d] = tokEmbd.dequant[size_t(prompt[t]) * H + d];
  hidden = rms(hidden, T, H, nullptr, kTargetRmsEps); // unweighted embedding norm

  std::vector<double> invFreq(64);
  for (uint32_t p = 0; p < 64; ++p) invFreq[p] = std::pow(500000.0, -double(2 * p) / 128.0);

  for (uint32_t l = 0; l < layout.layers; ++l) {
    const auto &lw = layers[l];
    const auto norm1 = rms(hidden, T, H, lw.attnNorm.data(), kTargetRmsEps);
    const auto qAll = matmul(norm1, T, lw.wq);
    const auto gAll = matmul(norm1, T, lw.wgate);
    const auto kAll = matmul(norm1, T, lw.wk);
    const auto vAll = matmul(norm1, T, lw.wv);

    const bool rotated = !(layout.unrotatedLayers >> l & 1);
    const auto prepHead = [&](const double *src, const std::vector<double> &w, uint32_t pos) {
      double ss = 0.0;
      for (uint32_t d = 0; d < 128; ++d) ss += src[d] * src[d];
      const double inv = 1.0 / std::sqrt(ss / 128.0 + kTargetRmsEps);
      std::vector<double> out(128);
      for (uint32_t d = 0; d < 128; ++d) out[d] = src[d] * inv * w[d];
      if (rotated) {
        for (uint32_t p = 0; p < 64; ++p) {
          const double c = std::cos(double(pos) * invFreq[p]), s = std::sin(double(pos) * invFreq[p]);
          const double x0 = out[p], x1 = out[p + 64];
          out[p] = x0 * c - x1 * s;
          out[p + 64] = x0 * s + x1 * c;
        }
      }
      return out;
    };

    std::vector<double> Q(size_t(T) * qWidth), K(size_t(T) * kvWidth);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t h = 0; h < 32; ++h) {
        auto qh = prepHead(&qAll[size_t(t) * qWidth + h * 128], lw.qNorm, t);
        std::copy(qh.begin(), qh.end(), &Q[size_t(t) * qWidth + h * 128]);
      }
      for (uint32_t h = 0; h < 2; ++h) {
        auto kh = prepHead(&kAll[size_t(t) * kvWidth + h * 128], lw.kNorm, t);
        std::copy(kh.begin(), kh.end(), &K[size_t(t) * kvWidth + h * 128]);
      }
    }

    std::vector<double> attnOut(size_t(T) * qWidth, 0.0);
    const double qScale = 1.0 / std::sqrt(128.0);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t h = 0; h < 32; ++h) {
        const uint32_t kh = h / 16;
        std::vector<double> scores(t + 1);
        double maxS = -1e30;
        for (uint32_t s = 0; s <= t; ++s) {
          double dot = 0.0;
          for (uint32_t d = 0; d < 128; ++d) dot += Q[size_t(t) * qWidth + h * 128 + d] * K[size_t(s) * kvWidth + kh * 128 + d];
          scores[s] = dot * qScale;
          maxS = std::max(maxS, scores[s]);
        }
        double denom = 0.0;
        for (double &sc : scores) {
          sc = std::exp(sc - maxS);
          denom += sc;
        }
        for (uint32_t d = 0; d < 128; ++d) {
          double sum = 0.0;
          for (uint32_t s = 0; s <= t; ++s) sum += (scores[s] / denom) * vAll[size_t(s) * kvWidth + kh * 128 + d];
          attnOut[size_t(t) * qWidth + h * 128 + d] = sum * sigmoid(gAll[size_t(t) * qWidth + h * 128 + d]);
        }
      }
    }

    const auto woOut = matmul(attnOut, T, lw.wo);
    const auto postAttn = rms(woOut, T, H, lw.postAttnNorm.data(), kPostNormEps);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += postAttn[i];

    const auto norm2 = rms(hidden, T, H, lw.ffnNorm.data(), kTargetRmsEps);
    const auto fg = matmul(norm2, T, lw.fgate);
    const auto fu = matmul(norm2, T, lw.fup);
    std::vector<double> swiglu(fg.size());
    for (size_t i = 0; i < fg.size(); ++i) swiglu[i] = silu(fg[i]) * fu[i];
    const auto fd = matmul(swiglu, T, lw.fdown);
    const auto postFfn = rms(fd, T, H, lw.postFfnNorm.data(), kPostNormEps);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += postFfn[i];
    if (l == 0 || l == 2) {
      const uint32_t slot = (l == 0) ? 0 : 1;
      double capErr = 0.0;
      for (uint32_t t = 0; t < T; ++t)
        for (uint32_t d = 0; d < H; ++d) {
          const float gVal = bf16ToFloat(gpuCaptured[(size_t(t) * 2 + slot) * H + d]);
          capErr = std::max(capErr, std::fabs(double(gVal) - hidden[size_t(t) * H + d]));
        }
      require(capErr <= 0.08, "tiny MuseGlimmer captured hidden state diverges on layer " + std::to_string(l) +
                                  ": capErr=" + std::to_string(capErr));
    }
  }

  const auto finalHidden = rms(std::vector<double>(hidden.begin() + size_t(T - 1) * H, hidden.end()), 1, H,
                               outNorm.data(), kTargetRmsEps);
  const auto refLogits = matmul(finalHidden, 1, lmHead);
  double maxErr = 0.0;
  for (uint32_t v = 0; v < V; ++v) {
    const double want = double(kMuseLogitSoftcap) * std::tanh((refLogits[v] * kMuseLogitScale) / kMuseLogitSoftcap);
    maxErr = std::max(maxErr, std::fabs(double(gpuLogits[v]) - want));
  }
  require(maxErr <= 0.08, "tiny MuseGlimmer prefill logits diverge from fp64 reference: maxErr=" + std::to_string(maxErr));

  runtime.end(1);
  std::cout << "muse-glimmer tiny Q8_0 GGUF round-trip & 4-layer prefill PASS (max logit err " << maxErr << ")\n";
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: muse-glimmer METALLIB\n";
      return 2;
    }
    try {
      metal::MetalBackend backend(argv[1]);
      testConfigInspection();
      testNormalization(backend);
      testLogitFinish(backend);
      testPagedAttentionKv2(backend);
      testSyntheticTargetGguf(backend);
      testSyntheticTargetGguf(backend, true);
      std::cout << "Muse-Glimmer-1.5 tests PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "muse-glimmer test failed: " << error.what() << '\n';
      return 1;
    }
  }
}
