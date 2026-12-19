#pragma once

// Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B; GGUF architecture
// muse-glimmer, text model type muse_glimmer_text): a 52-layer dense causal
// transformer with 3:1 hybrid Sliding Window Attention (2048 tokens, RoPE
// theta 500,000) and unrotated Global Attention (NoPE), sigmoid-gated
// attention outputs, post-attention and post-FFN RMS norms (1e-8) before
// residual additions, unweighted RMS normalization (1e-5) of initial token
// embeddings, and a softcapped (20.0) scaled (logit_scale) vocabulary head;
// and its perception encoder, whose embeddings take the same normalization
// in the encoder (ops::MuseGlimmerVision).

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace splash::model {

// Layers 0,1,2, 4,5,6, ... use a 2048-token sliding window with RoPE; every
// fourth layer (3, 7, ..., 51) attends every key without RoPE (NoPE).
inline constexpr uint64_t kMuseGlimmerSlidingLayers = [] {
  uint64_t layers = 0;
  for (uint32_t layer = 0; layer < 52; ++layer)
    if (layer % 4 != 3) layers |= uint64_t{1} << layer;
  return layers;
}();

inline constexpr uint64_t kMuseGlimmerUnrotatedLayers =
    ~kMuseGlimmerSlidingLayers & ((uint64_t{1} << 52) - 1);

struct MuseGlimmerLayout final : QwenHybridLayout {
  static constexpr std::string_view modelType = "muse_glimmer_text";
  static constexpr std::string_view ggufArchitecture = "muse-glimmer";
  // Its perception encoder (ops::kMuseGlimmerVisionLayout), from a
  // muse-glimmer mmproj (model/MuseGlimmerVision.hpp). Its text model rotates
  // an image's rows at their own positions, one after another, as text
  // (Runtime's ropePosition), not by Qwen's M-RoPE.
  static constexpr ops::VisionTower visionTower = ops::VisionTower::MuseGlimmer;

  constexpr MuseGlimmerLayout()
      : QwenHybridLayout{{.nativeContextTokens = 1'048'576,
                          .layers = 52,
                          .hiddenSize = 6656,
                          .vocabularySize = 202'048,
                          .packedFullWidth = 8704,
                          .attentionWidth = 4096,
                          .attentionQueryHeads = 32,
                          .attentionKvHeads = 2,
                          .attentionHeadDimension = 128,
                          .attentionGate = true,
                          .float32NormsOnly = true,
                          .attentionNormMean = 1.0F,
                          .rotaryPairs = 64,
                          .rotaryTheta = 500'000.0F,
                          .slidingWindow = 2048,
                          .slidingLayers = kMuseGlimmerSlidingLayers,
                          .unrotatedLayers = kMuseGlimmerUnrotatedLayers,
                          .fullAttentionPeriod = 1,
                          .maskToken = 201818,
                          .stopTokens = {200001, 200008},
                          .logitSoftcap = 20.0F,
                          .unweightedEmbeddingNorm = true,
                          .rmsEpsilon = 1e-5,
                          .postNormEpsilon = 1e-8,
                          .logitScale = 0.19611613513818404F,
                          .draftUsesTargetSoftcap = false,
                          .ffnKind = QwenFfnKind::Dense,
                          .intermediateSize = 19'968},
                         "Muse-Glimmer-1.5"} {}
  bool operator==(const MuseGlimmerLayout &) const = default;
};

struct MuseGlimmerLayerWeights final {
  ops::NormWeights inputNorm;
  QwenMixerWeights mixer;
  ops::NormWeights postAttentionNorm;
  ops::NormWeights ffnNorm;
  ops::Projection gateProjection;
  ops::Projection upProjection;
  ops::Projection downProjection;
  ops::NormWeights postFfnNorm;
};

[[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const MuseGlimmerLayerWeights &layer) noexcept;
[[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const MuseGlimmerLayerWeights &layer) noexcept;

using MuseGlimmerWeights = QwenTargetWeights<MuseGlimmerLayout, MuseGlimmerLayerWeights>;

[[nodiscard]] MuseGlimmerWeights
loadMuseGlimmerWeights(metal::MetalBackend &backend, MuseGlimmerLayout layout,
                       const QwenTargetFiles &files);

} // namespace splash::model
