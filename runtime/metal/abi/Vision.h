#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The epsilon of each vision tower's LayerNorms, which its GGUF must state:
// Qwen3.5's and Inkling 2's; unsuffixed, as SPLASH_RMS_EPSILON.
#define SPLASH_VISION_NORM_EPSILON 1e-6
#define SPLASH_INKLING_VISION_NORM_EPSILON 1e-5
// The base of Inkling 2's axial RoPE, transformers' default, which a
// config states only as rope_parameters.rope_theta.
#define SPLASH_INKLING_VISION_ROPE_THETA 10000.0
// Muse Glimmer 1.5's tower: its LayerNorms' epsilon (layer_norm_eps), the base
// of its 2D RoPE (rope_parameters.rope_theta), the side of its attention
// windows in patches (pos_emb_height), and the epsilon of the weightless RMS
// norm its embeddings take before the text model (perception_emb_norm, the
// text model's rms_norm_eps).
#define SPLASH_MUSE_VISION_NORM_EPSILON 1e-5
#define SPLASH_MUSE_VISION_ROPE_THETA 10000.0
#define SPLASH_MUSE_VISION_WINDOW 32u
#define SPLASH_MUSE_EMBEDDING_NORM_EPSILON 1e-5

struct VisionGridParams {
  uint32_t grid_height;
  uint32_t grid_width;
};

static_assert(sizeof(VisionGridParams) == 8,
              "Vision grid parameters are 8 bytes on both sides");

// Inkling 2's patchify: its grid in patches and the image's own pixels at its
// top left; the rest is its padding, which the encoder takes as the reference
// pads it (-1 on the 0-255 scale), where the frame's bytes hold zero.
struct InklingPatchifyParams {
  uint32_t grid_height;
  uint32_t grid_width;
  uint32_t content_height;
  uint32_t content_width;
};

static_assert(sizeof(InklingPatchifyParams) == 16,
              "Inkling patchify parameters are 16 bytes on both sides");

struct VisionQkvParams {
  uint32_t tokens;
  uint32_t padded_tokens;
};

static_assert(sizeof(VisionQkvParams) == 8,
              "Vision QKV parameters are 8 bytes on both sides");

// Muse Glimmer's grid and the rows of its per-head query, key and value
// planes, which run past its tokens so that a window's whole key tiles stay
// inside them (ops::MuseGlimmerVision): the residual stream holds its patches
// in window order, each 32x32-patch window's row-major after the windows
// before it.
struct MuseVisionParams {
  uint32_t grid_height;
  uint32_t grid_width;
  uint32_t tokens;
  uint32_t plane_rows;
};

static_assert(sizeof(MuseVisionParams) == 16,
              "Muse vision parameters are 16 bytes on both sides");
