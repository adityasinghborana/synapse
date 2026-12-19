// Muse Glimmer 1.5's vision tower's own kernels (ops/MuseGlimmerVision.cpp):
// pixel patchify, the position rows with the rotary tables, the query, key
// and value preparation of its 2D RoPE, and the pixel shuffle into the
// projector's rows. Its projections, norms and attention are the shared
// dense operators (shared/dense_linear.metal, shared/normalization.metal,
// shared/dense_attention.metal), as the other towers' are.
//
// Token order: the residual stream holds the image's patches in window
// order, as transformers' MuseGlimmerVisionModel reorders them after its
// first LayerNorm (window_index): the grid's 32x32-patch windows row-major,
// the last of a row or column of windows as narrow as the grid leaves it,
// and each window's patches row-major within it. Every per-token operator
// is the same in any order, and a window's patches are consecutive rows, so
// its attention is a dense attention over its rows alone; the blocks that
// attend the whole image read every row.

#include "metal/abi/Vision.h"
#include <metal_stdlib>

using namespace metal;

constant ushort kMuseHeads = 16;
constant ushort kMuseHeadDim = 96;
constant ushort kMuseHidden = 1536;
constant ushort kMusePatch = 14;
constant ushort kMuseMerge = 2;
// A patch's 1176 values [channel, frame, patch-row, patch-col] of its two
// temporal slices, the same frame twice (the processor's patchify), as the
// image orders its patch embedding's input, padded with zeros to the GEMM's
// 1280.
constant ushort kMuseFrames = 2;
constant ushort kMusePatchValues = 3 * 2 * 14 * 14;
constant ushort kMusePatchDim = 1280;
constant ushort kMuseGridSide = 32; // learned position table is 32 x 32
constant uint kMuseWindow = SPLASH_MUSE_VISION_WINDOW;
constant float kMuseRopeTheta = SPLASH_MUSE_VISION_ROPE_THETA;

// The window-order row of the patch at (row, column) of a grid of
// grid_height x grid_width patches.
inline uint muse_window_row(uint row, uint column, uint grid_height, uint grid_width) {
    uint window_row = row / kMuseWindow, window_column = column / kMuseWindow;
    uint height = min(kMuseWindow, grid_height - window_row * kMuseWindow);
    uint width = min(kMuseWindow, grid_width - window_column * kMuseWindow);
    return window_row * kMuseWindow * grid_width + height * kMuseWindow * window_column +
        (row - window_row * kMuseWindow) * width + (column - window_column * kMuseWindow);
}

// The (row, column) of the patch at window-order row `token`.
inline uint2 muse_window_cell(uint token, uint grid_height, uint grid_width) {
    uint band = kMuseWindow * grid_width;
    uint window_row = token / band;
    uint rest = token - window_row * band;
    uint height = min(kMuseWindow, grid_height - window_row * kMuseWindow);
    uint window_column = rest / (height * kMuseWindow);
    uint within = rest - window_column * height * kMuseWindow;
    uint width = min(kMuseWindow, grid_width - window_column * kMuseWindow);
    return uint2(window_row * kMuseWindow + within / width,
                 window_column * kMuseWindow + within % width);
}

// Patchify: uint8 RGB pixels (H, W, 3), H and W 14 per patch, into bf16
// patch rows (patches, 1280) in window order, normalized x / 127.5 - 1
// (mean and deviation 0.5 on the 0-1 scale), each frame of the two the
// same, the columns past a patch's 1176 values zero, so the patch embedding
// reads finite rows.
kernel void muse_vision_patchify(
    device const uchar *pixels [[buffer(0)]],
    device bfloat *patches [[buffer(1)]],
    constant MuseVisionParams &params [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    device bfloat *row = patches + ulong(token) * kMusePatchDim;
    uint2 cell = muse_window_cell(token, params.grid_height, params.grid_width);
    uint image_width = params.grid_width * kMusePatch;
    for (uint feature = thread_index; feature < kMusePatchDim; feature += 256) {
        if (feature >= kMusePatchValues) {
            row[feature] = bfloat(0.0f);
            continue;
        }
        uint channel = feature / (kMuseFrames * kMusePatch * kMusePatch);
        uint within = feature % (kMusePatch * kMusePatch);
        uint y = cell.x * kMusePatch + within / kMusePatch;
        uint x = cell.y * kMusePatch + within % kMusePatch;
        float value = float(pixels[(ulong(y) * image_width + x) * 3 + channel]);
        row[feature] = bfloat(value * (1.0f / 127.5f) - 1.0f);
    }
}

// The two taps and weights of a grid index along one side, as transformers'
// get_vision_bilinear_indices_and_weights takes them: F.grid_sample without
// aligned corners and with zero padding, so a tap past the table's edge
// weighs nothing.
inline void muse_bilinear_taps(uint index, uint size, thread uint *tap, thread float *weight) {
    float source = (float(index) + 0.5f) * (float(kMuseGridSide) / float(size)) - 0.5f;
    float lower = floor(source);
    float fraction = source - lower;
    for (uint offset = 0; offset < 2; ++offset) {
        float position = lower + float(offset);
        bool valid = position >= 0.0f && position <= float(kMuseGridSide - 1);
        tap[offset] = uint(clamp(position, 0.0f, float(kMuseGridSide - 1)));
        weight[offset] = valid ? (offset ? fraction : 1.0f - fraction) : 0.0f;
    }
}

// The fp32 rows the patch embedding adds to: each patch's position, the
// learned 32x32 table resampled to the grid; and each row's rotary tables,
// 96 cos and sin per token: a head's first 48 values rotate in interleaved
// pairs by the column, the last 48 by the row, pair i at the frequency
// theta^(-2i / 48), at the patch's 1-based (row, column). The GGUF's q and k
// projections hold transformers' rotate-half halves interleaved (its
// converter's _unpermute_for_rope), whose pairs these are.
kernel void muse_vision_prepare_positions(
    device const bfloat *table [[buffer(0)]],
    device float *hidden [[buffer(1)]],
    device float *rope_cos [[buffer(2)]],
    device float *rope_sin [[buffer(3)]],
    constant MuseVisionParams &params [[buffer(4)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    device float *out = hidden + ulong(token) * kMuseHidden;
    uint2 cell = muse_window_cell(token, params.grid_height, params.grid_width);
    uint row_taps[2], column_taps[2];
    float row_weights[2], column_weights[2];
    muse_bilinear_taps(cell.x, params.grid_height, row_taps, row_weights);
    muse_bilinear_taps(cell.y, params.grid_width, column_taps, column_weights);
    for (uint dim = thread_index; dim < kMuseHidden; dim += 256) {
        float blended = 0.0f;
        for (uint h = 0; h < 2; ++h) {
            for (uint w = 0; w < 2; ++w) {
                blended += row_weights[h] * column_weights[w] *
                    float(table[(ulong(row_taps[h]) * kMuseGridSide + column_taps[w]) * kMuseHidden + dim]);
            }
        }
        out[dim] = blended;
    }

    if (thread_index < kMuseHeadDim) {
        constexpr uint half_dim = kMuseHeadDim / 2;
        uint pair = (thread_index % half_dim) / 2;
        uint axis = thread_index < half_dim ? cell.y + 1 : cell.x + 1;
        float inverse = precise::pow(kMuseRopeTheta, -float(2 * pair) / float(half_dim));
        float angle = float(axis) * inverse;
        rope_cos[ulong(token) * kMuseHeadDim + thread_index] = precise::cos(angle);
        rope_sin[ulong(token) * kMuseHeadDim + thread_index] = precise::sin(angle);
    }
}

// QKV preparation: the rotary embedding of interleaved pairs (x0, x1) ->
// (x0 cos - x1 sin, x1 cos + x0 sin) on queries and keys, and the scatter of
// q, k and v (each row's [0, 1536), [1536, 3072), [3072, 4608), head-major)
// into (heads, plane_rows, 96). Rows from `tokens` on are zero, so every
// whole 128-key tile a window or the whole image reads is finite under the
// softmax mask.
kernel void muse_vision_qkv_prepare(
    device const bfloat *qkv [[buffer(0)]],
    device const float *rope_cos [[buffer(1)]],
    device const float *rope_sin [[buffer(2)]],
    device bfloat *queries [[buffer(3)]],
    device bfloat *keys [[buffer(4)]],
    device bfloat *values [[buffer(5)]],
    constant MuseVisionParams &params [[buffer(6)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    const bool valid = token < params.tokens;
    device const bfloat *row = qkv + ulong(token) * 3 * kMuseHidden;
    device const float *cos_row = rope_cos + ulong(token) * kMuseHeadDim;
    device const float *sin_row = rope_sin + ulong(token) * kMuseHeadDim;
    for (uint index = thread_index; index < kMuseHidden; index += 256) {
        uint head = index / kMuseHeadDim;
        uint dim = index % kMuseHeadDim;
        ulong plane = (ulong(head) * params.plane_rows + token) * kMuseHeadDim + dim;
        if (!valid) {
            queries[plane] = bfloat(0.0f);
            keys[plane] = bfloat(0.0f);
            values[plane] = bfloat(0.0f);
            continue;
        }
        uint partner = index ^ 1;
        float sign = (dim & 1) ? 1.0f : -1.0f;
        float cos_value = cos_row[dim];
        float sin_value = sin_row[dim];
        queries[plane] = bfloat(float(row[index]) * cos_value + sign * float(row[partner]) * sin_value);
        keys[plane] = bfloat(float(row[kMuseHidden + index]) * cos_value +
            sign * float(row[kMuseHidden + partner]) * sin_value);
        values[plane] = row[2 * kMuseHidden + index];
    }
}

// The pixel shuffle into the projector's rows: merged token o of the
// (H / 2) x (W / 2) grid, row-major, takes its 2x2 patches s = 2 dy + dx of
// the normalized rows (window order) channel-outer, value c of patch s at
// c * 4 + s of its row of 6144, as transformers' pixel_shuffle lays them
// out.
kernel void muse_vision_pixel_shuffle(
    device const bfloat *normalized [[buffer(0)]],
    device bfloat *merged [[buffer(1)]],
    constant MuseVisionParams &params [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    uint merged_width = params.grid_width / kMuseMerge;
    uint merged_row = token / merged_width, merged_column = token % merged_width;
    uint sources[4];
    for (uint s = 0; s < 4; ++s) {
        sources[s] = muse_window_row(merged_row * kMuseMerge + s / kMuseMerge,
                                     merged_column * kMuseMerge + s % kMuseMerge,
                                     params.grid_height, params.grid_width);
    }
    device bfloat *out = merged + ulong(token) * kMuseHidden * 4;
    for (uint channel = thread_index; channel < kMuseHidden; channel += 256) {
        for (uint s = 0; s < 4; ++s)
            out[channel * 4 + s] = normalized[ulong(sources[s]) * kMuseHidden + channel];
    }
}

static_assert(kMuseHeads * kMuseHeadDim == kMuseHidden, "Muse Glimmer's heads cover its width");
