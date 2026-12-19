#include "model/MuseGlimmer.hpp"
#include "model/QwenTargetLoader.hpp"

namespace splash::model {

const ops::BlockMoeWeights *qwenMoeBlock(const MuseGlimmerLayerWeights &) noexcept { return nullptr; }

std::optional<ops::SwiGluProjections> denseFfn(const MuseGlimmerLayerWeights &layer) noexcept {
  return ops::SwiGluProjections{&layer.gateProjection, &layer.upProjection, &layer.downProjection};
}

MuseGlimmerWeights loadMuseGlimmerWeights(metal::MetalBackend &backend, MuseGlimmerLayout layout,
                                          const QwenTargetFiles &files) {
  return loadQwenTarget<MuseGlimmerWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        MuseGlimmerWeights result;
        result.layout = layout;
        result.layers.reserve(layout.layers);
        for (uint32_t index = 0; index < layout.layers; ++index) {
          WeightFile file = loader.layer(index);
          MuseGlimmerLayerWeights &layer = result.layers.emplace_back();
          layer.inputNorm = format.norm(file, layout.hiddenSize, "input-norm");
          QwenAttentionWeights attention;
          ops::BlockWeights packed;
          uint32_t offset = 0;
          const auto append = [&](std::string_view name) {
            auto segment = readQuantizedSegment(file, name);
            segment.columnOffset = offset;
            offset += segment.outputSize;
            packed.segments.push_back(std::move(segment));
          };
          for (uint32_t head = 0; head < layout.attentionQueryHeads; ++head) {
            append("attn-q-head");
            append("attn-gate-head");
          }
          append("attn-k");
          append("attn-v");
          attention.inputProjection = {layout.packedFullWidth, layout.hiddenSize, std::move(packed)};
          attention.queryNorm = format.norm(file, layout.attentionHeadDimension, "query-norm");
          attention.keyNorm = format.norm(file, layout.attentionHeadDimension, "key-norm");
          attention.outputProjection = format.projection(file, layout.hiddenSize, layout.attentionWidth,
                                                        "attention-output");
          layer.mixer = std::move(attention);
          layer.postAttentionNorm = format.norm(file, layout.hiddenSize, "post-attention-norm");
          layer.ffnNorm = format.norm(file, layout.hiddenSize, "ffn-norm");
          layer.gateProjection = format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-gate");
          layer.upProjection = format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-up");
          layer.downProjection = format.projection(file, layout.hiddenSize, layout.intermediateSize, "mlp-down");
          layer.postFfnNorm = format.norm(file, layout.hiddenSize, "post-ffn-norm");
          file.finish();
          result.files.push_back(file.record());
        }
        readQwenTargetHead(result, layout, loader, format);
        return result;
      });
}

} // namespace splash::model
