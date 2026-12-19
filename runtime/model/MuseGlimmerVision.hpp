#pragma once

// Muse Glimmer 1.5's vision tower (ops::kMuseGlimmerVisionLayout) from a clip
// muse-glimmer mmproj (GGUF, as llama.cpp's converter writes it): its image's
// plan, an mmproj's binding to that plan, and its weights read back from the
// image. The image (vision/model.bin, every tensor BF16 but a Q8_0 mmproj's
// projections) holds, in order:
//  - the patch embedding [1536][588] as the GGUF orders a patch's values
//    ([channel, patch-row, patch-col], its two temporal slices summed),
//    stored with zero columns to 640, and its zero bias;
//  - the 32x32 position table, one row of 1536 per cell;
//  - the LayerNorm before the blocks (ln_pre), weight and bias;
//  - each block's LayerNorm, q, k and v stacked into one [4608][1536]
//    projection and their biases, the attention output and its bias, the
//    MLP's LayerNorm, up and down projections with their biases;
//  - the LayerNorm after the blocks (ln_post);
//  - the adapter's two matrices and the language projection, each with a
//    zero bias.
// Every tensor of an F32, F16 or BF16 mmproj is exact in BF16; a Q8_0
// mmproj's projections are its Q8_0 blocks as a GGUF image's planes, and a
// Q8_0 tensor that is none of them is refused (vision::placeQ8Matrices). Its
// q and k hold transformers' rotate-half halves interleaved, as the
// converter writes them (_unpermute_for_rope), which the tower's RoPE pairs
// take (muse_glimmer_vision.metal).

#include "model/GgufFile.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

namespace splash::model {

// The image's sections, bound to no source.
[[nodiscard]] vision::Plan museGlimmerVisionPlan(const ops::VisionLayout &layout);

// Binds every section of plan to its tensors in gguf, a muse-glimmer mmproj
// of the layout's tower, whose every tensor the tower uses; a projection of
// Q8_0 tensors is stored as their planes (vision::placeQ8Matrices).
void bindMuseGlimmerMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, vision::Plan &plan);

// The tower's weights as views of its image, written from `plan`.
[[nodiscard]] ops::VisionWeights readMuseGlimmerVision(WeightFile &file, const ops::VisionLayout &layout,
                                                       const vision::Plan &plan);

} // namespace splash::model
