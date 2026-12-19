#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Vision.hpp"

#include <array>
#include <cstdint>

namespace splash::ops {

// Muse Glimmer 1.5's vision tower (kMuseGlimmerVisionLayout), from an
// image's pixels resized to whole 28-pixel merge units (the frontend's
// preparation, server/images.py prepare_muse_glimmer) to bf16 language
// embeddings, as transformers' MuseGlimmerModel.get_image_features computes
// them:
//  - patchify: 14-pixel RGB patches normalized x / 127.5 - 1, one row each,
//    in window order (muse_glimmer_vision.metal);
//  - their embedding (no bias) plus the learned 32x32 position table
//    resampled to the grid (bilinear, half-pixel, zero padding), then a
//    LayerNorm (ln_pre, epsilon 1e-5) that starts the fp32 residual stream;
//  - 50 pre-norm blocks: attention of 16 heads of 96 with a 2D RoPE
//    (interleaved pairs, columns then rows, theta 10000, 1-based positions)
//    within each 32x32-patch window, but over the whole image in every
//    fourth block and the last; and an exact-GELU MLP of 8960;
//  - a LayerNorm (ln_post), the 2x2 pixel shuffle into rows of 6144, the
//    adapter 6144 -> GELU 4096 -> GELU 4096 and the language projection to
//    the text width, all without biases, and the weightless RMS norm of each
//    embedding (perception_emb_norm).
// Every matrix is bf16, or Q8_0 as its mmproj gives it (DenseWeights::
// quantized), activations bf16 between fp32 epilogues, the residual fp32.
class MuseGlimmerVision final : public ImageEncoder {
public:
  [[nodiscard]] static uint64_t scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);

  // Throws unless `model` holds every weight of the tower its layout names.
  MuseGlimmerVision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches);
  MuseGlimmerVision(const MuseGlimmerVision &) = delete;
  MuseGlimmerVision &operator=(const MuseGlimmerVision &) = delete;

  [[nodiscard]] uint64_t arenaBytes() const noexcept override { return arena_.allocatedBytes(); }
  [[nodiscard]] uint32_t maximumPatches() const noexcept override { return maximumPatches_; }

  void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings) const override;

private:
  enum class Scratch : uint32_t {
    Patches,
    RopeCos,
    RopeSin,
    Hidden,
    Normalized,
    Qkv,
    Intermediate,
    Queries,
    Keys,
    Values,
    Context,
    Count,
  };

  [[nodiscard]] const metal::MetalBuffer &scratch(Scratch tensor) const noexcept {
    return scratch_[static_cast<uint32_t>(tensor)];
  }
  // A view of `tensor` from `offsetBytes` on to its end, through which a
  // window's attention reads and writes its rows.
  [[nodiscard]] metal::MetalBuffer scratchFrom(Scratch tensor, uint64_t offsetBytes) const;

  metal::MetalBackend &backend_;
  const VisionWeights &model_;
  uint32_t maximumPatches_ = 0;
  // The rows of each head's query, key and value plane.
  uint32_t planeRows_ = 0;
  DenseLinear dense_;
  metal::MetalBuffer arena_;
  std::array<uint64_t, static_cast<uint32_t>(Scratch::Count)> offsets_{};
  std::array<uint64_t, static_cast<uint32_t>(Scratch::Count)> sizes_{};
  metal::MetalBuffer scratch_[static_cast<uint32_t>(Scratch::Count)];
};

} // namespace splash::ops
