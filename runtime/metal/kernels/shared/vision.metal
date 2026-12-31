// The Qwen3.5 vision tower's own kernels (ops/Vision.cpp). Tokens are in spatial-merge-block-major
// order: each four consecutive patches are one 2x2 unit.

#include "metal/abi/DenseAttention.h"
#include "metal/abi/Vision.h"
#include "metal/kernels/common/merge_blocks.h"
#include <metal_stdlib>

using namespace metal;

constant ushort kVisionHeads = 16;
constant ushort kVisionHeadDim = 72;
constant ushort kVisionHidden = 1152;
constant ushort kVisionPatch = 16;
constant ushort kVisionPatchDim = 1536;  // 3 channels x 2 temporal x 16 x 16
constant ushort kVisionGridSide = 48;    // learned position table is 48 x 48
constant float kVisionRopeTheta = 10000.0f;

// uint8 RGB (H, W, 3) to rows of (channel, temporal, row, col) features in [-1, 1], the one frame
// repeated along the temporal dimension.

kernel void vision_patchify(
    device const uchar *pixels [[buffer(0)]],
    device bfloat *patches [[buffer(1)]],
    constant VisionGridParams &params [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    uint2 position = merge_block_position(token, params.grid_width);
    uint image_width = params.grid_width * kVisionPatch;
    device bfloat *row = patches + ulong(token) * kVisionPatchDim;
    for (uint feature = thread_index; feature < kVisionPatchDim;
         feature += 256) {
        uint channel = feature / (2 * kVisionPatch * kVisionPatch);
        uint within = feature % (kVisionPatch * kVisionPatch);
        uint patch_row = within / kVisionPatch;
        uint patch_col = within % kVisionPatch;
        ulong pixel = (ulong(position.x * kVisionPatch + patch_row) *
                           image_width +
                       position.y * kVisionPatch + patch_col) * 3 + channel;
        row[feature] = bfloat(float(pixels[pixel]) * (1.0f / 127.5f) - 1.0f);
    }
}

// The bilinear (align-corners) resample of the position table, and the 2D rope tables, 18
// frequencies each for row and column, repeated across both rotation halves.

inline void vision_bilinear_taps(uint index, uint size, thread uint *tap,
                                 thread float *weight) {
    float source = size > 1
        ? float(index) * float(kVisionGridSide - 1) / float(size - 1)
        : 0.0f;
    float lower = floor(source);
    for (uint offset = 0; offset < 2; ++offset) {
        float position = lower + float(offset);
        tap[offset] = uint(clamp(position, 0.0f, float(kVisionGridSide - 1)));
        weight[offset] = max(1.0f - fabs(source - position), 0.0f);
    }
}

template <ushort kHidden, ushort kHeadDim>
inline void vision_prepare_positions_impl(
    device const bfloat *table,
    device float *hidden,
    device float *rope_cos,
    device float *rope_sin,
    constant VisionGridParams &params,
    uint token,
    uint thread_index)
{
    device float *out = hidden + ulong(token) * kHidden;
    uint2 position = merge_block_position(token, params.grid_width);
    uint row_taps[2], col_taps[2];
    float row_weights[2], col_weights[2];
    vision_bilinear_taps(position.x, params.grid_height, row_taps, row_weights);
    vision_bilinear_taps(position.y, params.grid_width, col_taps, col_weights);

    for (uint dim = thread_index; dim < kHidden; dim += 256) {
        float blended = 0.0f;
        for (uint h = 0; h < 2; ++h) {
            for (uint w = 0; w < 2; ++w) {
                blended += row_weights[h] * col_weights[w] *
                    float(table[(ulong(row_taps[h]) * kVisionGridSide +
                                 col_taps[w]) * kHidden + dim]);
            }
        }
        out[dim] = blended;
    }

    if (thread_index < kHeadDim) {
        constexpr uint frequencies = kHeadDim / 4;
        uint frequency = thread_index % frequencies;
        bool column = (thread_index / frequencies) & 1;
        float inverse = pow(kVisionRopeTheta,
                            -float(2 * frequency) / float(kHeadDim / 2));
        float angle = float(column ? position.y : position.x) * inverse;
        rope_cos[ulong(token) * kHeadDim + thread_index] = cos(angle);
        rope_sin[ulong(token) * kHeadDim + thread_index] = sin(angle);
    }
}

kernel void vision_prepare_positions(
    device const bfloat *table [[buffer(0)]],
    device float *hidden [[buffer(1)]],
    device float *rope_cos [[buffer(2)]],
    device float *rope_sin [[buffer(3)]],
    constant VisionGridParams &params [[buffer(4)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    vision_prepare_positions_impl<kVisionHidden, kVisionHeadDim>(
        table, hidden, rope_cos, rope_sin, params, token, thread_index);
}

kernel void vision_prepare_positions_h1024_d64(
    device const bfloat *table [[buffer(0)]],
    device float *hidden [[buffer(1)]],
    device float *rope_cos [[buffer(2)]],
    device float *rope_sin [[buffer(3)]],
    constant VisionGridParams &params [[buffer(4)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    vision_prepare_positions_impl<1024, 64>(
        table, hidden, rope_cos, rope_sin, params, token, thread_index);
}

// Q, K: (heads, padded_tokens, padded_head_dim); V: (heads, padded_tokens, head_dim). Padded tokens are zeros, finite
// under the softmax mask.

template <ushort kHidden, ushort kHeadDim>
inline void vision_qkv_prepare_impl(
    device const bfloat *qkv,
    device const float *rope_cos,
    device const float *rope_sin,
    device bfloat *queries,
    device bfloat *keys,
    device bfloat *values,
    constant VisionQkvParams &params,
    uint token,
    uint thread_index)
{
    constexpr ushort kQkDim = splash_dense_attention_padded(kHeadDim);
    constexpr ushort half_dim = kHeadDim / 2;
    const bool valid = token < params.tokens;
    device const bfloat *row =
        qkv + ulong(token) * 3 * kVisionHeads * kHeadDim;
    device const float *cos_row = rope_cos + ulong(token) * kHeadDim;
    device const float *sin_row = rope_sin + ulong(token) * kHeadDim;

    for (uint index = thread_index;
         index < uint(kVisionHeads) * kQkDim; index += 256) {
        uint head = index / kQkDim;
        uint dim = index % kQkDim;
        ulong head_row = ulong(head) * params.padded_tokens + token;
        ulong plane = head_row * kQkDim + dim;
        if (!valid || dim >= kHeadDim) {
            queries[plane] = bfloat(0.0f);
            keys[plane] = bfloat(0.0f);
            if (dim < kHeadDim) {
                values[head_row * kHeadDim + dim] = bfloat(0.0f);
            }
            continue;
        }
        uint base = head * kHeadDim + dim;
        uint rotated = head * kHeadDim +
            (dim < half_dim ? dim + half_dim : dim - half_dim);
        float sign = dim < half_dim ? -1.0f : 1.0f;
        float cos_value = cos_row[dim];
        float sin_value = sin_row[dim];
        queries[plane] = bfloat(float(row[base]) * cos_value +
            sign * float(row[rotated]) * sin_value);
        keys[plane] = bfloat(float(row[kHidden + base]) * cos_value +
            sign * float(row[kHidden + rotated]) * sin_value);
        values[head_row * kHeadDim + dim] =
            bfloat(float(row[2 * kHidden + base]));
    }
}

kernel void vision_qkv_prepare(
    device const bfloat *qkv [[buffer(0)]],
    device const float *rope_cos [[buffer(1)]],
    device const float *rope_sin [[buffer(2)]],
    device bfloat *queries [[buffer(3)]],
    device bfloat *keys [[buffer(4)]],
    device bfloat *values [[buffer(5)]],
    constant VisionQkvParams &params [[buffer(6)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    vision_qkv_prepare_impl<kVisionHidden, kVisionHeadDim>(
        qkv, rope_cos, rope_sin, queries, keys, values, params, token, thread_index);
}

kernel void vision_qkv_prepare_h1024_d64(
    device const bfloat *qkv [[buffer(0)]],
    device const float *rope_cos [[buffer(1)]],
    device const float *rope_sin [[buffer(2)]],
    device bfloat *queries [[buffer(3)]],
    device bfloat *keys [[buffer(4)]],
    device bfloat *values [[buffer(5)]],
    constant VisionQkvParams &params [[buffer(6)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    vision_qkv_prepare_impl<1024, 64>(
        qkv, rope_cos, rope_sin, queries, keys, values, params, token, thread_index);
}
