#include "MuseGlimmerVision.hpp"

#include "Checked.hpp"
#include "metal/abi/Vision.h"
#include "ops/BufferExtent.hpp"
#include "ops/DenseAttention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops {
namespace {

using metal::CommandGraph;
using metal::MetalBuffer;

constexpr uint64_t kBf16Bytes = 2;
constexpr uint64_t kFloatBytes = 4;

// The one tower muse_glimmer_vision.metal is specialized for; its
// projections' sizes are DenseLinear's to check (requireWeights). Its heads
// of 96 need no padding for the dense attention.
constexpr VisionLayout kTower = kMuseGlimmerVisionLayout;
static_assert(kTower.headDimension == 96 && kTower.heads * kTower.headDimension == kTower.hiddenSize &&
                  kTower.mergedHiddenSize == kTower.hiddenSize * kTower.spatialMerge * kTower.spatialMerge,
              "Muse Glimmer vision kernels' assumptions");
constexpr uint32_t kWindow = SPLASH_MUSE_VISION_WINDOW;

// The rows of each head's query, key and value plane for an encoder of
// maximumPatches: its tokens' whole key tiles and one tile more, so that a
// window's attention, which reads whole 128-key tiles from its first row,
// stays inside them.
uint32_t planeRows(uint32_t maximumPatches) {
  return DenseAttention::paddedKeys(maximumPatches) + 128;
}

// Scratch tensor byte sizes for one encoder sized to maximumPatches. The
// projections read whole row tiles, attention whole key tiles; the pixel
// shuffle's rows (merged, 6144) and the adapter's two outputs (merged, 4096)
// reuse the q/k/v, intermediate and context rows.
std::array<uint64_t, 11> scratchLayout(const VisionLayout &layout, uint32_t maximumPatches) {
  const uint64_t rows = DenseLinear::paddedRows(maximumPatches);
  const uint64_t mergedRows = DenseLinear::paddedRows(maximumPatches / 4);
  const uint64_t hidden = layout.hiddenSize;
  const uint64_t plane = uint64_t{layout.heads} * planeRows(maximumPatches) * layout.headDimension;
  const uint64_t projector = layout.projectorHiddenSize;
  return {
      rows * layout.paddedPatchDimension * kBf16Bytes,                                     // Patches
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes,                       // RopeCos
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes,                       // RopeSin
      rows * hidden * kFloatBytes,                                                         // Hidden
      rows * hidden * kBf16Bytes,                                                          // Normalized
      std::max(rows * 3 * hidden, mergedRows * layout.mergedHiddenSize) * kBf16Bytes,      // Qkv
      std::max(rows * layout.intermediateSize, mergedRows * projector) * kBf16Bytes,       // Intermediate
      plane * kBf16Bytes,                                                                  // Queries
      plane * kBf16Bytes,                                                                  // Keys
      plane * kBf16Bytes,                                                                  // Values
      std::max(rows * hidden, mergedRows * projector) * kBf16Bytes,                        // Context
  };
}

void requireLayout(const VisionLayout &layout) {
  if (layout != visionLayout(VisionTower::MuseGlimmer, layout.outputHiddenSize) || !layout.outputHiddenSize)
    throw std::invalid_argument("Muse Glimmer vision kernels are specialized for its 50-block tower");
}

// Every weight the kernels read: bf16 [output][input] matrices, or Q8_0
// planes of them (the blocks' and the projector's), with a bias per output
// (the patch embedding's and the projector's zero), LayerNorm weights and
// biases, and the learned position of every cell of the grid.
void requireWeights(const VisionWeights &model) {
  const VisionLayout &layout = model.layout;
  if (model.blocks.size() != layout.depth)
    throw std::invalid_argument("vision tower holds " + std::to_string(model.blocks.size()) + " blocks, needs " +
                                std::to_string(layout.depth));
  const uint32_t hidden = layout.hiddenSize, merged = layout.mergedHiddenSize,
                 projector = layout.projectorHiddenSize;
  DenseLinear::requireWeights(model.patchEmbedding, hidden, layout.paddedPatchDimension, "vision patch embedding");
  requireBytes(model.positionTable,
               uint64_t{layout.positionGridSide} * layout.positionGridSide * hidden * kBf16Bytes,
               "vision position table");
  Normalization::requireLayer(model.inputNorm, hidden, "vision input norm");
  for (const VisionBlock &block : model.blocks) {
    Normalization::requireLayer(block.norm1, hidden, "vision attention norm");
    DenseLinear::requireWeights(block.qkv, 3 * hidden, hidden, "vision q/k/v");
    DenseLinear::requireWeights(block.projection, hidden, hidden, "vision attention projection");
    Normalization::requireLayer(block.norm2, hidden, "vision MLP norm");
    DenseLinear::requireWeights(block.upProjection, layout.intermediateSize, hidden, "vision up projection");
    DenseLinear::requireWeights(block.downProjection, hidden, layout.intermediateSize, "vision down projection");
  }
  Normalization::requireLayer(model.mergerNorm, hidden, "vision output norm");
  DenseLinear::requireWeights(model.mergerUpProjection, projector, merged, "vision adapter first projection");
  DenseLinear::requireWeights(model.mergerDownProjection, projector, projector, "vision adapter second projection");
  DenseLinear::requireWeights(model.mergerOutputProjection, layout.outputHiddenSize, projector,
                              "vision language projection");
}

// Whether block `index` of `depth` attends the whole image: every fourth and
// the last (vision_config.layer_types full_attention); the others attend
// their window.
constexpr bool attendsWholeImage(uint32_t index, uint32_t depth) noexcept {
  return (index + 1) % 4 == 0 || index + 1 == depth;
}

// A window of the grid in window order: its first row and its rows.
struct Window final {
  uint32_t begin = 0;
  uint32_t rows = 0;
};

// The grid's windows, in the order muse_glimmer_vision.metal lays their
// patches out.
std::vector<Window> windows(ImageGrid grid) {
  std::vector<Window> result;
  uint32_t cursor = 0;
  for (uint32_t row = 0; row < grid.height; row += kWindow) {
    const uint32_t height = std::min(kWindow, grid.height - row);
    for (uint32_t column = 0; column < grid.width; column += kWindow) {
      const uint32_t width = std::min(kWindow, grid.width - column);
      result.push_back({cursor, height * width});
      cursor += height * width;
    }
  }
  return result;
}

} // namespace

uint64_t MuseGlimmerVision::scratchBytes(const VisionLayout &layout, uint32_t maximumPatches) {
  requireLayout(layout);
  if (!maximumPatches || maximumPatches % 4)
    throw std::invalid_argument("vision scratch must cover a positive multiple of four patches");
  uint64_t total = 0;
  for (uint64_t bytes : scratchLayout(layout, maximumPatches)) {
    const uint64_t aligned = alignUp(bytes);
    if (aligned > std::numeric_limits<uint64_t>::max() - total)
      throw std::overflow_error("vision scratch byte count overflows");
    total += aligned;
  }
  return total;
}

MuseGlimmerVision::MuseGlimmerVision(metal::MetalBackend &backend, const VisionWeights &model,
                                     uint32_t maximumPatches)
    : backend_(backend), model_(model), maximumPatches_(maximumPatches), planeRows_(planeRows(maximumPatches)),
      dense_(backend.capabilities()) {
  const uint64_t total = scratchBytes(model.layout, maximumPatches);
  requireWeights(model);
  // New backend buffers are zero-filled, so padding rows read by whole tiles
  // start finite.
  arena_ = backend.allocateBuffer(total, metal::BufferStorage::Shared, "vision-scratch");
  uint64_t cursor = 0;
  const auto layout = scratchLayout(model.layout, maximumPatches);
  for (uint32_t index = 0; index < layout.size(); ++index) {
    offsets_[index] = cursor;
    sizes_[index] = layout[index];
    scratch_[index] = backend.view(arena_, cursor, layout[index]);
    cursor += alignUp(layout[index]);
  }
  if (cursor != total) throw std::logic_error("vision scratch arena mismatch");
}

MetalBuffer MuseGlimmerVision::scratchFrom(Scratch tensor, uint64_t offsetBytes) const {
  const auto index = static_cast<uint32_t>(tensor);
  if (offsetBytes >= sizes_[index]) throw std::logic_error("vision window lies past its scratch tensor");
  return backend_.view(arena_, offsets_[index] + offsetBytes, sizes_[index] - offsetBytes);
}

void MuseGlimmerVision::encode(CommandGraph &graph, ImageGrid grid, const MetalBuffer &pixels,
                               const MetalBuffer &embeddings) const {
  const VisionLayout &layout = model_.layout;
  if (!grid.valid() || grid.patches() > maximumPatches_)
    throw std::invalid_argument("image grid exceeds the vision encoder");
  requireBytes(pixels, grid.pixelBytes(layout.patchSize), "image pixel");
  requireBytes(embeddings, uint64_t{grid.mergedTokens()} * layout.outputHiddenSize * kBf16Bytes, "image embedding");

  const auto tokens = static_cast<uint32_t>(grid.patches());
  const uint32_t merged = grid.mergedTokens();
  const uint32_t hiddenSize = layout.hiddenSize, headDimension = layout.headDimension;
  const uint32_t projector = layout.projectorHiddenSize;
  const float epsilon = static_cast<float>(SPLASH_MUSE_VISION_NORM_EPSILON);
  const MuseVisionParams params{grid.height, grid.width, tokens, planeRows_};
  const float scale = 1.0F / std::sqrt(static_cast<float>(headDimension));
  const MetalBuffer &hidden = scratch(Scratch::Hidden);
  const MetalBuffer &normalized = scratch(Scratch::Normalized);
  const MetalBuffer &qkv = scratch(Scratch::Qkv);
  const MetalBuffer &context = scratch(Scratch::Context);
  const MetalBuffer &intermediate = scratch(Scratch::Intermediate);

  // Each head's plane of every token, its rows from `begin` on: queries,
  // keys and values of 96 dimensions, and the output straight into the
  // context rows the projection reads, each head's 96 dimensions after the
  // heads before it.
  const auto attention = [&](uint32_t begin) {
    const uint64_t planeOffset = uint64_t{begin} * headDimension * kBf16Bytes;
    const auto plane = [&](Scratch tensor) {
      return HeadTensor{begin ? scratchFrom(tensor, planeOffset) : scratch(tensor), planeRows_ * headDimension,
                        headDimension};
    };
    const MetalBuffer output =
        begin ? scratchFrom(Scratch::Context, uint64_t{begin} * hiddenSize * kBf16Bytes) : context;
    return DenseAttentionTensors{plane(Scratch::Queries), plane(Scratch::Keys), plane(Scratch::Values),
                                 {output, headDimension, hiddenSize}};
  };
  const DenseAttentionTensors whole = attention(0);
  // A window's tensors, views made once for every windowed block.
  std::vector<std::pair<DenseAttentionTensors, uint32_t>> windowed;
  for (const Window &window : windows(grid)) windowed.emplace_back(attention(window.begin), window.rows);

  graph.add("muse_vision_patchify", {pixels, scratch(Scratch::Patches)}, params, {tokens, 1, 1});
  // The positions start the rows the patch embedding (it has no bias) adds
  // to; the LayerNorm after it starts the residual stream.
  graph.add("muse_vision_prepare_positions",
            {model_.positionTable, hidden, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin)}, params,
            {tokens, 1, 1});
  dense_.add(graph, model_.patchEmbedding, hiddenSize, layout.paddedPatchDimension, scratch(Scratch::Patches), hidden,
             tokens, DenseEpilogue::Residual);
  Normalization::addLayer(graph, hidden, model_.inputNorm, hidden, hiddenSize, tokens, epsilon,
                          FloatOutput::Float32);

  for (uint32_t index = 0; index < layout.depth; ++index) {
    const VisionBlock &block = model_.blocks[index];
    Normalization::addLayer(graph, hidden, block.norm1, normalized, hiddenSize, tokens, epsilon);
    dense_.add(graph, block.qkv, 3 * hiddenSize, hiddenSize, normalized, qkv, tokens);
    // Rows past the tokens are zeroed so every 128-key tile is finite under
    // the softmax mask.
    graph.add("muse_vision_qkv_prepare",
              {qkv, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin), scratch(Scratch::Queries),
               scratch(Scratch::Keys), scratch(Scratch::Values)},
              params, {planeRows_, 1, 1});
    if (attendsWholeImage(index, layout.depth)) {
      DenseAttention::add(graph, whole, layout.heads, headDimension, tokens, scale);
    } else {
      // A window's patches are consecutive rows, which attend each other
      // alone: its keys past its rows lie past its dispatch's rows and are
      // masked.
      for (const auto &[tensors, rows] : windowed)
        DenseAttention::add(graph, tensors, layout.heads, headDimension, rows, scale);
    }
    dense_.add(graph, block.projection, hiddenSize, hiddenSize, context, hidden, tokens, DenseEpilogue::Residual);
    Normalization::addLayer(graph, hidden, block.norm2, normalized, hiddenSize, tokens, epsilon);
    dense_.add(graph, block.upProjection, layout.intermediateSize, hiddenSize, normalized, intermediate, tokens,
               DenseEpilogue::GeluErf);
    dense_.add(graph, block.downProjection, hiddenSize, layout.intermediateSize, intermediate, hidden, tokens,
               DenseEpilogue::Residual);
  }

  // ln_post, then the pixel shuffle into the adapter's rows (merged, 6144),
  // which the q/k/v rows hold; its two GELU projections into the
  // intermediate and context rows, and the language projection into the
  // embeddings, which their weightless RMS norm leaves in place.
  Normalization::addLayer(graph, hidden, model_.mergerNorm, normalized, hiddenSize, tokens, epsilon);
  graph.add("muse_vision_pixel_shuffle", {normalized, qkv}, params, {merged, 1, 1});
  dense_.add(graph, model_.mergerUpProjection, projector, layout.mergedHiddenSize, qkv, intermediate, merged,
             DenseEpilogue::GeluErf);
  dense_.add(graph, model_.mergerDownProjection, projector, projector, intermediate, context, merged,
             DenseEpilogue::GeluErf);
  dense_.add(graph, model_.mergerOutputProjection, layout.outputHiddenSize, projector, context, embeddings, merged);
  Normalization::addUnweightedRms(graph, embeddings, embeddings, layout.outputHiddenSize, merged,
                                  static_cast<float>(SPLASH_MUSE_EMBEDDING_NORM_EPSILON));
}

} // namespace splash::ops
