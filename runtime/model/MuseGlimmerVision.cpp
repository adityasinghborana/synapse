#include "model/MuseGlimmerVision.hpp"

#include "Checked.hpp"
#include "metal/abi/Vision.h"
#include "model/WeightLayout.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using vision::Plan;
using vision::Section;

// A section of the image and the mmproj tensors it is written from: none for
// a zero bias, several stacked for q, k and v.
struct Planned {
  Section section;
  std::vector<std::string> tensors;
};

// The image's sections in file order, each 16 KiB aligned after the header
// block.
std::vector<Planned> sections(const ops::VisionLayout &l) {
  std::vector<Planned> result;
  const auto add = [&](std::vector<std::string> tensors, std::string label, uint32_t rows, uint32_t columns = 1,
                       uint32_t storedColumns = 0, bool projection = false) {
    const bool stacked = tensors.size() > 1;
    result.push_back({{.mlx = {},
                       .gguf = std::move(label),
                       .rows = rows,
                       .columns = columns,
                       .storedRows = rows,
                       .storedColumns = storedColumns ? storedColumns : columns,
                       .stacked = stacked,
                       .projection = projection},
                      std::move(tensors)});
  };
  // A block's or the projector's matrix, which may be stored as Q8_0 planes
  // (vision::placeQ8Matrices).
  const auto projection = [&](std::vector<std::string> tensors, std::string label, uint32_t rows, uint32_t columns) {
    add(std::move(tensors), std::move(label), rows, columns, 0, true);
  };
  const auto norm = [&](const std::string &name) {
    add({name + ".weight"}, name + ".weight", l.hiddenSize);
    add({name + ".bias"}, name + ".bias", l.hiddenSize);
  };
  // The patch embedding: one GGUF tensor per temporal slice (.weight and
  // .weight.1), each [channel, patch-row, patch-col], which the writer
  // interleaves into the image's [channel, frame, patch-row, patch-col].
  add({"v.patch_embd.weight", "v.patch_embd.weight.1"}, "v.patch_embd.weight", l.hiddenSize, l.patchDimension,
      l.paddedPatchDimension);
  result.back().section.stacked = false;
  result.back().section.patch = true;
  add({}, "patch embedding bias", l.hiddenSize);
  add({"v.position_embd.weight"}, "v.position_embd.weight", l.positionGridSide * l.positionGridSide, l.hiddenSize);
  norm("v.pre_ln");
  for (uint32_t i = 0; i < l.depth; ++i) {
    const std::string block = "v.blk." + std::to_string(i) + ".";
    norm(block + "ln1");
    projection({block + "attn_q.weight", block + "attn_k.weight", block + "attn_v.weight"},
               block + "attn_qkv.weight", 3 * l.hiddenSize, l.hiddenSize);
    add({block + "attn_q.bias", block + "attn_k.bias", block + "attn_v.bias"}, block + "attn_qkv.bias",
        3 * l.hiddenSize);
    projection({block + "attn_out.weight"}, block + "attn_out.weight", l.hiddenSize, l.hiddenSize);
    add({block + "attn_out.bias"}, block + "attn_out.bias", l.hiddenSize);
    norm(block + "ln2");
    projection({block + "ffn_up.weight"}, block + "ffn_up.weight", l.intermediateSize, l.hiddenSize);
    add({block + "ffn_up.bias"}, block + "ffn_up.bias", l.intermediateSize);
    projection({block + "ffn_down.weight"}, block + "ffn_down.weight", l.hiddenSize, l.intermediateSize);
    add({block + "ffn_down.bias"}, block + "ffn_down.bias", l.hiddenSize);
  }
  norm("v.post_ln");
  projection({"mm.0.weight"}, "mm.0.weight", l.projectorHiddenSize, l.mergedHiddenSize);
  add({}, "mm.0.bias", l.projectorHiddenSize);
  projection({"mm.1.weight"}, "mm.1.weight", l.projectorHiddenSize, l.projectorHiddenSize);
  add({}, "mm.1.bias", l.projectorHiddenSize);
  projection({"mm.2.weight"}, "mm.2.weight", l.outputHiddenSize, l.projectorHiddenSize);
  add({}, "mm.2.bias", l.outputHiddenSize);
  return result;
}

// The metadata of a clip muse-glimmer mmproj of this layout: its projector
// type (which llama.cpp's converter writes as clip.vision.projector_type),
// its sizes, LayerNorm epsilon and normalization (mean and deviation 0.5,
// x / 127.5 - 1 on the 0-255 scale).
void requireMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  const GgufMetadata &metadata = gguf.metadata();
  auto kind = metadata.stringValue("clip.vision.projector_type");
  if (!kind) kind = metadata.stringValue("clip.projector_type");
  // llama.cpp's converter names it muse-glimmer; Muse Glimmer 1.5's own
  // mmproj releases muse-glimmer-1.5.
  if (metadata.architecture() != "clip" || (kind != "muse-glimmer" && kind != "muse-glimmer-1.5"))
    throw WeightStoreError("unsupported vision GGUF architecture");
  for (const auto &[key, expected] : std::initializer_list<std::pair<const char *, uint64_t>>{
           {"clip.vision.projection_dim", layout.outputHiddenSize},
           {"clip.vision.patch_size", layout.patchSize},
           {"clip.vision.embedding_length", layout.hiddenSize},
           {"clip.vision.feed_forward_length", layout.intermediateSize},
           {"clip.vision.block_count", layout.depth},
           {"clip.vision.attention.head_count", layout.heads}})
    if (metadata.unsignedValue(key) != expected) throw WeightStoreError(std::string("vision metadata mismatch: ") + key);
  // Its merge, which the converter states; llama.cpp takes 2 without it.
  if (const auto merge = metadata.unsignedValue("clip.vision.spatial_merge_size"); merge && *merge != layout.spatialMerge)
    throw WeightStoreError("vision metadata mismatch: clip.vision.spatial_merge_size");
  // GGUF states the epsilon as an F32.
  const auto epsilon = metadata.floatValue("clip.vision.attention.layer_norm_epsilon");
  if (!epsilon || !std::isfinite(*epsilon) ||
      static_cast<float>(*epsilon) != static_cast<float>(SPLASH_MUSE_VISION_NORM_EPSILON))
    throw WeightStoreError("vision LayerNorm epsilon mismatch");
  for (const char *key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
    const auto values = gguf.numericArray(key);
    if (!values || values->size() != 3 ||
        !std::all_of(values->begin(), values->end(), [](double x) { return x == 0.5; }))
      throw WeightStoreError("vision image normalization mismatch");
  }
}

// The shape a tensor of the section has in GGUF order (row length first):
// the patch embedding's [patch-col, patch-row, channel, output], a stacked
// part's rows of the section's, a vector's.
std::vector<uint64_t> tensorShape(const Section &s, uint32_t parts, uint32_t patchSize) {
  if (s.gguf == "v.patch_embd.weight") return {patchSize, patchSize, 3, s.rows};
  const uint64_t rows = s.rows / parts;
  if (s.columns == 1) return {rows};
  if (rows == 1) return {s.columns};
  return {s.columns, rows};
}

} // namespace

Plan museGlimmerVisionPlan(const ops::VisionLayout &layout) {
  Plan result{layout.depth, layout.patchSize, 0, {}};
  for (auto &[section, tensors] : sections(layout)) result.sections.push_back(std::move(section));
  vision::placeSections(result);
  return result;
}

void bindMuseGlimmerMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMetadata(gguf, layout);
  const std::vector<Planned> planned = sections(layout);
  if (planned.size() != plan.sections.size()) throw std::logic_error("Muse Glimmer vision plan mismatch");
  std::set<std::string, std::less<>> used;
  for (size_t index = 0; index < planned.size(); ++index) {
    Section &s = plan.sections[index];
    const std::vector<std::string> &tensors = planned[index].tensors;
    const auto shape = tensorShape(s, static_cast<uint32_t>(std::max<size_t>(tensors.size(), 1)), layout.patchSize);
    for (const std::string &name : tensors) {
      const GgufTensor &t = gguf.require(name);
      if (t.dims != shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
      const std::string dtype = ggmlTypeName(t.type);
      const auto refusal = [&](const std::string &reads) {
        return WeightStoreError("vision tensor " + name + " in " + gguf.source().path().string() + " is " + dtype +
                                "; preparation reads " + reads);
      };
      if (dtype != "BF16" && dtype != "F16" && dtype != "F32" && dtype != "Q8_0")
        throw refusal("BF16, F16, F32 or Q8_0");
      // A Q8_0 block holds 32 values of a row and the writer converts whole
      // blocks, so a row is whole blocks: not a vector's, of one value each.
      if (dtype == "Q8_0" && s.columns % 32)
        throw refusal("Q8_0 only in a matrix's rows of whole blocks of 32 values");
      used.insert(name);
      s.inputs.push_back({name, {&gguf.source(), dtype, t.dims, t.offset, t.bytes}});
    }
  }
  std::string unused;
  for (const auto &t : gguf.tensors())
    if (!used.contains(t.name)) unused += (unused.empty() ? "" : ", ") + t.name;
  if (!unused.empty())
    throw WeightStoreError("mmproj tensors the vision tower does not use: " + unused + " (" +
                           gguf.source().path().string() + ")");
  vision::placeQ8Matrices(plan);
}

ops::VisionWeights readMuseGlimmerVision(WeightFile &file, const ops::VisionLayout &layout, const Plan &plan) {
  const auto bytes = [](uint64_t rows, uint64_t columns) {
    return checkedMultiply<WeightStoreError>(checkedMultiply<WeightStoreError>(rows, columns, "vision weight elements"),
                                             kBFloat16Bytes, "vision weight bytes");
  };
  // The plan's projections stored as Q8_0 planes, by their section's name.
  std::set<std::string, std::less<>> q8;
  for (const Section &s : plan.sections)
    if (s.q8Planes) q8.insert(s.gguf);
  const auto affine = [&](uint32_t output, uint32_t input, std::string_view label,
                          std::string_view section = {}) -> ops::DenseWeights {
    ops::DenseWeights weights;
    if (q8.contains(section)) {
      weights.quantized = readQuantizedSegment(file, label);
      if (weights.quantized.formatId != GGUF_FMT_Q80 || weights.quantized.outputSize != output ||
          weights.quantized.inputSize != input)
        throw WeightStoreError("vision Q8_0 matrix does not match the layout: " + std::string(label));
    } else {
      weights.weight = file.section(bytes(output, input), label);
    }
    weights.bias = file.section(bytes(output, 1), label);
    return weights;
  };
  const auto norm = [&](std::string_view label) -> ops::LayerNormWeights {
    return {file.section(bytes(layout.hiddenSize, 1), label), file.section(bytes(layout.hiddenSize, 1), label)};
  };
  ops::VisionWeights result;
  result.layout = layout;
  result.patchEmbedding = affine(layout.hiddenSize, layout.paddedPatchDimension, "patch-embed");
  result.positionTable =
      file.section(bytes(uint64_t{layout.positionGridSide} * layout.positionGridSide, layout.hiddenSize),
                   "position-table");
  result.inputNorm = norm("input-norm");
  result.blocks.reserve(layout.depth);
  for (uint32_t index = 0; index < layout.depth; ++index) {
    const std::string name = "v.blk." + std::to_string(index) + ".";
    ops::VisionBlock block;
    block.norm1 = norm("norm1");
    block.qkv = affine(3 * layout.hiddenSize, layout.hiddenSize, "qkv", name + "attn_qkv.weight");
    block.projection = affine(layout.hiddenSize, layout.hiddenSize, "proj", name + "attn_out.weight");
    block.norm2 = norm("norm2");
    block.upProjection = affine(layout.intermediateSize, layout.hiddenSize, "fc1", name + "ffn_up.weight");
    block.downProjection = affine(layout.hiddenSize, layout.intermediateSize, "fc2", name + "ffn_down.weight");
    result.blocks.push_back(std::move(block));
  }
  result.mergerNorm = norm("output-norm");
  result.mergerUpProjection =
      affine(layout.projectorHiddenSize, layout.mergedHiddenSize, "adapter-fc1", "mm.0.weight");
  result.mergerDownProjection =
      affine(layout.projectorHiddenSize, layout.projectorHiddenSize, "adapter-fc2", "mm.1.weight");
  result.mergerOutputProjection =
      affine(layout.outputHiddenSize, layout.projectorHiddenSize, "language-projection", "mm.2.weight");
  return result;
}

} // namespace splash::model
