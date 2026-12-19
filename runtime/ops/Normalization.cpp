#include "Normalization.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Normalization.h"
#include "ops/BufferExtent.hpp"

#include <utility>
#include <stdexcept>

namespace splash::ops {

std::string normKernel(std::string_view name, const NormWeights &weights, uint32_t width) {
  requireBytes(weights.buffer, weights.bytes(width), "norm weight");
  return std::string(name) + (weights.float32 ? "_f32" : "");
}

void Normalization::requireLayer(const LayerNormWeights &weights, uint32_t width, const std::string &name) {
  requireBytes(weights.weight, uint64_t{width} * 2, name + " weight");
  requireBytes(weights.bias, uint64_t{width} * 2, name + " bias");
}

void Normalization::addLayer(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                             const LayerNormWeights &weights, const metal::MetalBuffer &output, uint32_t width,
                             uint32_t rows, float epsilon, FloatOutput outputElement) {
  // The weights are requireLayer's, which their owner checks once.
  requireBytes(input, uint64_t{rows} * width * 4, "norm input");
  requireBytes(output, uint64_t{rows} * width * elementBytes(outputElement), "norm output");
  graph.add(outputElement == FloatOutput::Float32 ? "norm_layer_f32" : "norm_layer",
            {input, weights.weight, weights.bias, output}, LayerNormParams{width, epsilon}, {rows, 1, 1});
}

RmsNormEpilogueParams RmsNormEpilogue::params(uint32_t rows, uint32_t width, uint32_t tiles) const {
  if (!rows || rows > RMS_NORM_EPILOGUE_MAXIMUM_ROWS || !width || width % 4 || !tiles)
    throw std::invalid_argument("invalid RMS norm epilogue");
  requireBytes(weights.buffer, weights.bytes(width), "RMS norm epilogue weights");
  requireBytes(output, uint64_t{rows} * width * sizeof(uint16_t), "RMS norm epilogue output");
  requireBytes(partials, partialsBytes(tiles, rows), "RMS norm epilogue partials");
  requireBytes(counter, kCounterBytes, "RMS norm epilogue counter");
  return {rows, width, tiles, weights.float32 ? 1u : 0u};
}

PreparedInput Normalization::addRms(metal::CommandGraph &graph,
                                    metal::MetalBuffer input,
                                    const NormWeights &weight,
                                    metal::MetalBuffer output, uint32_t width,
                                    uint32_t rows, LinearScratch scratch,
                                    LinearInput layout, float epsilon) {
  const uint64_t bytes = uint64_t{rows} * width * 2;
  requireBytes(input, bytes, "norm input");
  requireBytes(output, bytes, "norm output");
  if (epsilon != static_cast<float>(SPLASH_RMS_EPSILON)) {
    if (layout != LinearInput::Plain) {
      if (!weight.float32) throw std::invalid_argument("custom epsilon table RMS norm requires F32 weights");
      requireTableScratch(scratch, layout, width, rows);
      graph.add(normKernel(std::string("norm_rms_eps") + tableSuffix(layout) + "_decode", weight, width),
                {input, weight.buffer, output, scratch.input, scratch.sums}, RmsNormEpsParams{width, epsilon},
                {rows, 1, 1});
      return {std::move(output), layout};
    }
    graph.add(normKernel("norm_rms_eps", weight, width), {std::move(input), weight.buffer, output},
              RmsNormEpsParams{width, epsilon}, {rows, 1, 1});
    return {};
  }
  if (layout != LinearInput::Plain) {
    requireTableScratch(scratch, layout, width, rows);
    graph.add(normKernel(std::string("norm_rms") + tableSuffix(layout) + "_decode", weight, width),
              {input, weight.buffer, output, scratch.input, scratch.sums}, width, {rows, 1, 1});
    return {std::move(output), layout};
  }
  if (rows <= SPLASH_STAGED_NORM_ROWS && width <= SPLASH_STAGED_NORM_WIDTH && width % 4 == 0)
    graph.add(normKernel("norm_rms_staged", weight, width), {std::move(input), weight.buffer, output},
              width, {rows, 1, 1}, {SPLASH_STAGED_NORM_THREADS, 1, 1});
  else
    graph.add(normKernel("norm_rms", weight, width), {std::move(input), weight.buffer, output},
              width, {rows, 1, 1});
  return {};
}

void Normalization::addUnweightedRms(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer output,
                                   uint32_t width, uint32_t rows, float epsilon) {
  const uint64_t bytes = uint64_t{rows} * width * 2;
  requireBytes(input, bytes, "norm input");
  requireBytes(output, bytes, "norm output");
  graph.add("norm_rms_unweighted_eps", {std::move(input), std::move(output)}, RmsNormEpsParams{width, epsilon},
            {rows, 1, 1});
}

void Normalization::addPostResidualRms(metal::CommandGraph &graph, metal::MetalBuffer input, const NormWeights &weight,
                                     metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t width,
                                     uint32_t rows, float epsilon) {
  if (!weight.float32) throw std::invalid_argument("post-residual RMS norm requires F32 weights");
  const uint64_t bytes = uint64_t{rows} * width * 2;
  requireBytes(input, bytes, "norm input");
  requireBytes(residual, bytes, "norm residual");
  requireBytes(output, bytes, "norm output");
  graph.add(normKernel("norm_rms_residual_eps", weight, width),
            {std::move(input), weight.buffer, std::move(residual), std::move(output)},
            RmsNormEpsParams{width, epsilon}, {rows, 1, 1});
}

} // namespace splash::ops
