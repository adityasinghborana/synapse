# Synapse

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon%20(macOS%2026.4%2B)-black.svg)](#quick-start)

**A standalone local inference engine for Apple Silicon, tuned for high-throughput MoE serving and 1M-token context on 24 GB unified memory.**

Synapse is built on top of **[Splash](https://github.com/incoai/splash)** (v1.8.2, Apache-2.0), preserving its specialized Metal kernels, [DFlash2](https://inco.ai/blog/dflash2/) speculative decoding, automatic memory planner, SSD KV spilling, and OpenAI/Anthropic-compatible HTTP server, while adding Apple Silicon bandwidth calibration, MoE `ExpertStore` scheduling optimizations, heterogeneous quantization splicing, and 1M-context serving scripts.

---

## Benchmarks (Apple M4 Pro, 16-Core GPU, 24 GB Unified Memory)

Measured on `Qwen4-35B-A3B` (5-prompt agent/coding suite via [`scripts/bench.sh`](scripts/bench.sh); logit fidelity measured across 96 prefixes via [`dev/benchmarks/logit_compare.py`](dev/benchmarks/logit_compare.py) against `UD-Q4_K_M`):

| Configuration | Residency | Wall Avg / Max | Decode Avg / Max | Avg TTFT | Top-1 Agreement vs `UD-Q4_K_M` | Median KL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `UD-Q4_K_M` (Splash 1.8.0 baseline, 32K ctx) | Partial SSD spill | 37.4 / 44.4 tok/s | 50.6 tok/s | — | — (reference) | — |
| `UD-Q4_K_M` + **Synapse engine opts** (16K ctx) | 63.5% (6,502 / 10,240) | 52.8 / 69.4 tok/s | 68.5 / 83.1 tok/s | 659.8 ms | — (reference) | — |
| `UD-IQ2_M` + calibrated BW (32K ctx) | 100% (12,529 MiB) | 102.9 / 128.5 tok/s | 112.4 / 136.1 tok/s | 127.8 ms | 92.71% (89/96) | 1.60e-3 |
| **`hybrid-iq2nonexp-q4early4`** (16K ctx, `MEM=18200M`) | **100%** (13,273 MiB) | **107.2 / 149.3 tok/s** | **120.4 / 159.5 tok/s** | 131.2 ms | **93.75% (90/96)** | **6.45e-4** |
| **`hybrid-iq2nonexp-q4early4`** (**1M / 1024K ctx**, SSD KV spill, GUI load) | 80% floor (10,848 MiB) | — | 72.4 cold / 77.9 warm tok/s | 133.8 ms (warm) | **93.75% (90/96)** | **6.45e-4** |

> **Why `hybrid-iq2nonexp-q4early4` works:** In `UD-IQ2_M`, early layers `blk.0..7` are compressed down to ~2 bits (`IQ2_S`), while `blk.8..39` remain ~3 bits (`IQ3_XXS`/`IQ3_S`). Upgrading only `blk.0..3` to `UD-Q4_K_M` while keeping `UD-IQ2_M`'s non-experts (`output.weight`, attention, routers — saving 751 MiB) fits **100% resident on 24 GB**, raises top-1 agreement above pure `UD-IQ2_M` (**93.75%** vs 92.71%), cuts median KL **2.5×**, and avoids cross-build LM-head boundary spikes.

### `Qwen3.5-4B` (`Q4_K_M`, untouched) + `SpaceB-Lab/Qwen3.5-4B-DFlash2`

Measured on the same **M4 Pro (16-core, 24 GB, `251.1 GB/s` probed DRAM)** with the untouched `Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf` (`2.708 GB`: `Q4_K` 55.8%, `Q6_K` 31.2%, `Q5_K` 12.8%, `F32` 0.1%; `int8` KV, `fp32` GDN state, `temp=0`, 3 prompts × 256 tokens):

| Engine / Configuration | `coding` | `math` | `prose` | Overall (wall) | `C=2` AGG | `C=4` AGG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama-server` plain (`-fa on`, `q8_0` KV) | 59.42 tok/s | 59.27 tok/s | 59.40 tok/s | 59.60 tok/s | — | — |
| `llama-server` + DFlash2 (`d2t98k-Q4_0`) | 105.43 tok/s | 108.39 tok/s | 77.03 tok/s | 95.03 tok/s | — | — |
| **Synapse plain** (`M=1`, no draft) | — | — | — | **76.3 tok/s** (`13.11 ms`, `213.6 GB/s` incl. state) | — | — |
| Synapse + DFlash2 (baseline `qwen3.5-4b`) | 182.8 tok/s (`171.90` wall) | 189.4 tok/s (`170.32` wall) | 149.9 tok/s (`145.51` wall) | 161.63 tok/s (`25.64 ms/cyc`) | 217.12 tok/s | 253.95 tok/s |
| **Synapse + DFlash2 (`kApple9ProRegisterTiers`)** | **208.3 tok/s** (`192.32` wall, 5.0 tok/cyc) | **197.8 tok/s** (`178.10` wall, 4.7 tok/cyc) | **158.7 tok/s** (`153.86` wall, 3.8 tok/cyc) | **173.27 tok/s** (`23.46 ms/cyc`, **`2.91×`** plain / **`1.82×`** llama+DFlash2) | **233.35 tok/s** (`116.7`/user) | **259.31 tok/s** (`64.8`/user) |

Longer decode reached **231.5 tok/s** (`5.5 tok/cyc`, 768 tok) on `coding` (unit tests pass) and **203.0 tok/s** (`4.9 tok/cyc`, 1,024 tok) on `math` (`120 km` / `240 km` exact). Target weights are never re-quantized; only the `BF16` DFlash2 draft (`1.56 GB`) is packed to `af4g64` (`624 MB`) in memory by Synapse at load time.

> **Apple9 M4 Pro roofline note:** Plain `M=1` hits **`85.1%`** of DRAM ceiling (`213.6 / 251.1 GB/s`). On `verify 8 + draft 8`, `Q6_K` `lm_head` hits `216–219 GB/s` (`86–87%`), while `Q4_K` (`14.22 MACs/byte`) is compute-bound on Apple9's FP32-pipe `bf16` `simdgroup_matrix` (`2.69 TMAC/s` measured peak → `189 GB/s` hard ceiling; Synapse runs at `147–150 GB/s`, `79%` of peak MMA). Tuned `S4` K-splits (`kApple9ProRegisterTiers`) cut `2560×9216` projection time by `7.0–8.9%` at `R=8` and `9.7–9.8%` at `R=16`.

---

## What Synapse Changed Over Upstream Splash

### 1. Metal Bandwidth Calibration & Benchmarking
- [`scripts/bw_probe.sh`](scripts/bw_probe.sh) & [`scripts/bw_probe.swift`](scripts/bw_probe.swift): Measures isolated GPU memory bandwidth using Splash's 256 MiB best-of-N buffer methodology (`251.97 GB/s` on M4 Pro 16-core).
- [`scripts/patch_calibration.py`](scripts/patch_calibration.py) & [`runtime/metal/DeviceCapabilities.hpp`](runtime/metal/DeviceCapabilities.hpp): Added `{GpuClass::Apple9, 16, 251'097'795'362}` snapped to Splash's 1.05ⁿ grid.
- [`dev/benchmarks/backend_benchmark.mm`](dev/benchmarks/backend_benchmark.mm): Added `--max-memory BYTES` so `--scenario logits` runs cleanly within 24 GB unified memory limits.

### 2. MoE `ExpertStore` & M4 Pro (`Apple9`) Kernel Calibration Improvements
- [`runtime/model/ExpertStore.cpp`](runtime/model/ExpertStore.cpp): Preserves Splash 1.8.2's ARC `SlotRecycler` and decode `read_ahead`, eliminates empty-round `SsdReaders::Batch` heap allocations, reuses `plannedExperts` buffers across loads, and skips redundant resize recalculations (`publish(false)`).
- [`runtime/ops/KernelCalibration.hpp`](runtime/ops/KernelCalibration.hpp): Enables 64-row MoE prefill tiles (`wideTileRoutes = 128`) for 16+ core Apple9 GPUs (`kApple9ProMoe`).
- [`runtime/model/StepCosts.hpp`](runtime/model/StepCosts.hpp): Uses 5 startup replays (`kReplays = 5`) for tighter median verify-row cost calibration within the 5-page startup runway.

### 3. Hybrid GGUF Tooling & Launch Scripts
- [`scripts/build_hybrid_gguf.py`](scripts/build_hybrid_gguf.py): Splices layer ranges across `UD-Q4_K_M` and `UD-IQ2_M` GGUF shards (`--nonexp-from {q4,q2}`, `--q4-layers`) while symlinking the shared 10.7 GiB `per_layer_token_embd.weight` shard 2.
- [`scripts/serve_hybrid.sh`](scripts/serve_hybrid.sh): Launches the hybrid model with `1048576` (`1M`) context, SSD KV spilling (`--max-cache-disk auto`), `--kv-format nvfp4`, `--state-format bf16`, and OpenAI/Anthropic endpoints on `127.0.0.1:8080`.
- [`scripts/serve_iq2.sh`](scripts/serve_iq2.sh), [`scripts/bench.sh`](scripts/bench.sh), [`scripts/ab_compare.py`](scripts/ab_compare.py), [`scripts/ssd_watch.sh`](scripts/ssd_watch.sh).

### 4. Muse Glimmer 1.5 (Dense Vision-Language) Support
- [`runtime/model/MuseGlimmer.hpp`](runtime/model/MuseGlimmer.hpp) & [`runtime/model/MuseGlimmer.cpp`](runtime/model/MuseGlimmer.cpp): a 52-layer **dense** causal transformer (no routed experts) with 3:1 hybrid Sliding-Window Attention (2048 tokens, RoPE θ 500 000) and unrotated NoPE global attention, sigmoid-gated attention outputs, dual post-residual RMS norms, and a softcapped (20.0) `logit_scale` vocabulary head.
- [`runtime/model/MuseGlimmerVision.hpp`](runtime/model/MuseGlimmerVision.hpp) & [`runtime/ops/MuseGlimmerVision.cpp`](runtime/ops/MuseGlimmerVision.cpp): its perception encoder, loaded from a `muse-glimmer` mmproj (14-pixel patches), which rotates an image's rows at their own positions as text rather than by M-RoPE.
- [`runtime/metal/kernels/shared/muse_glimmer_vision.metal`](runtime/metal/kernels/shared/muse_glimmer_vision.metal): the Metal vision kernels; [`dev/tests/engine/muse_glimmer_test.mm`](dev/tests/engine/muse_glimmer_test.mm) validates config inspection, normalization, logit finishing, KV2 gated paged attention (SWA-2047 RoPE + NoPE), and a Q8_0 GGUF round-trip.
- [`scripts/serve_muse_glimmer.sh`](scripts/serve_muse_glimmer.sh): launches Muse Glimmer 1.5 with its vision tower, a 1M-capable context, and OpenAI/Anthropic endpoints.

### 5. `Qwen3.5-4B` Dense Hybrid Support & Apple9 Pro Register Split Calibration
- [`runtime/model/Qwen3_8.hpp`](runtime/model/Qwen3_8.hpp) & [`runtime/model/ModelDescriptor.hpp`](runtime/model/ModelDescriptor.hpp): Adds `kQwen3_5_4BLayout` (32 layers, `hidden=2560`, `ffn=9216`, 3:1 GDN/attention with `gdnValueHeads=32`, `qHeads=16`, `kvHeads=4`, `headDim=256`, tied embeddings).
- [`runtime/model/GgufImage.cpp`](runtime/model/GgufImage.cpp): Tied-embedding fallback (`output.weight` → `token_embd.weight`) for checkpoints without a separate output tensor.
- [`runtime/metal/kernels/shared/attention_qkv.metal`](runtime/metal/kernels/shared/attention_qkv.metal), [`runtime/metal/kernels/shared/paged_attention.metal`](runtime/metal/kernels/shared/paged_attention.metal), & [`runtime/ops/PagedAttention.cpp`](runtime/ops/PagedAttention.cpp): Adds `_kv4_g4` (`16/4`, `headDim=256`) QKV, split, and reduce attention kernels.
- [`install/families.py`](install/families.py): Registers `Qwen3.5-4B` with default drafter `SpaceB-Lab/Qwen3.5-4B-DFlash2`.
- [`runtime/ops/KernelCalibration.hpp`](runtime/ops/KernelCalibration.hpp): Adds `kApple9ProRegisterTiers` (`{{4, 256}, {16, 1024, 4}, {16, 2560, 8}}`) for 11–20 core Apple9 GPUs (M3/M4 Pro), cutting `2560×9216` register projections by `7.0–9.8%` and lifting overall DFlash2 speed by `+7.2%` (`161.63 → 173.27 tok/s` wall, `8:8` cycle `25.64 → 23.46 ms`).

---

## Quick Start

### Option A: Download Pre-built Model (Fastest)

```bash
# 1. Clone and build Synapse
git clone https://github.com/adityasinghborana/synapse
cd synapse
make -j8

# 2. Download the pre-built hybrid model from Hugging Face
# (25.5 GB total - self-contained, no external dependencies)
huggingface-cli download adityaogresto/Qwen4-35B-A3B-Hybrid \
  --local-dir ./models/Qwen4-35B-A3B-Hybrid

# 3. Serve the model
./scripts/serve_hybrid.sh
```

### Option B: Build from Source

```bash
# 1. Clone and build Synapse
git clone https://github.com/adityasinghborana/synapse
cd synapse
make -j8

# 2. Build the hybrid GGUF (requires original Q4_K_M and IQ2_M models)
python3 scripts/build_hybrid_gguf.py \
  --q4-model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --iq2-model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_M \
  --output-dir ./models/Qwen4-35B-A3B-Hybrid

# 3. Serve the model
./scripts/serve_hybrid.sh
```

The model is self-contained (both GGUF shards included). No external dependencies beyond the DFlash2 draft model, which `serve_hybrid.sh` fetches automatically.

### Option B: Build from Source

### Build
```zsh
make install MODEL=unsloth/Qwen4-35B-A3B-GGUF
make -j8
```

### Build the Hybrid Model (`hybrid-iq2nonexp-q4early4`)
Requires `UD-Q4_K_M` and `UD-IQ2_M` cached in Hugging Face Hub (`~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/`) plus `incoai/Qwen4-35B-A3B-DFlash2`:

```zsh
.venv/bin/python scripts/build_hybrid_gguf.py \
  --nonexp-from q2 \
  --q4-layers 0,1,2,3 \
  --out-dir ../hybrid-models/iq2nonexp-q4early4
```

### Serve Locally (1M Context Default)
```zsh
./scripts/serve_hybrid.sh
```

Environment overrides in `scripts/serve_hybrid.sh`:
- **Max speed (< 80K context, 100% resident if RAM is free):**
  `MEM=18200M EXPERT_MEM=auto CTX=32768 CACHE_DISK=0 ./scripts/serve_hybrid.sh`
- **Machines with 32 GB+ RAM:**
  `MEM=auto EXPERT_MEM=auto ./scripts/serve_hybrid.sh` (or run pure `UD-Q4_K_M` directly)
- **Shorter thinking budget by default:**
  `./scripts/serve_hybrid.sh --default-reasoning-effort low`
- **Higher long-context KV precision + deterministic verification:**
  `KV_FORMAT=int8 ./scripts/serve_hybrid.sh --verify-rows all`

### Serve Inkling 2 Mini (MLX oQ3e)

Run the launcher from the repository root. It requires an Apple Silicon Mac with macOS 26.4+, Python 3.12–3.14, and the Xcode Metal toolchain.

```zsh
./scripts/serve_inkling.sh
```

On first run, Synapse downloads the target checkpoint and its DFlash2 draft from Hugging Face. [`mlx-community/Inkling-2-Mini-oQ3e-mtp`](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ3e-mtp) · [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)

The server defaults to `127.0.0.1:8081`, 8K context, BF16 KV, and an 18 GB Metal memory budget. Override the port, context, and budget with `PORT`, `CTX`, and `MEM`.

If you already have both checkpoints, pass their local directories.

```zsh
MODEL_DIR=/path/to/Inkling-2-Mini-oQ3e-mtp \
  DRAFT=/path/to/Inkling-2-Mini-DFlash2 \
  ./scripts/serve_inkling.sh
```

On a 24 GB M4 Pro, three warmed text requests at temperature 0 and 192 output tokens each reached a median **66.1 wall / 69.2 decode tok/s**, compared with **45.7 wall / 49.1 decode tok/s** on oMLX 0.8.4 with adaptive DSpark. Synapse served the original target weights with all routed experts resident. DFlash2 uses its separate draft, whose projections Synapse packs as 4-bit at load time. Greedy output varied across engines in this test. Vision was smoke-tested with an image request.

### Serve Muse Glimmer 1.5 (Dense VLM)

Muse Glimmer 1.5 is a 30B **dense** vision-language model (no routed experts), served from a `muse-glimmer` GGUF together with its `mmproj` perception encoder. Being dense, it has no `--expert-memory` knob: the whole model is resident or spilled as one unit.

```zsh
./scripts/serve_muse_glimmer.sh
```

The server defaults to `127.0.0.1:8080`, 32K context, `int8` KV, and the engine's automatic memory planner. Override with `MODEL`, `CTX`, `MEM`, `KV_FORMAT`, and `PORT`; point `MODEL_DIR` at a local checkpoint to serve offline, or set `LANGUAGE_ONLY=1` to skip the vision tower. The DFlash2 draft is taken from the family's released one; set `DRAFT` to override.

### Serve Qwen3.5-4B (GGUF + DFlash2)

```zsh
.venv/bin/python install/launcher.py serve \
  --model "HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive" \
  --model-dir /path/to/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf \
  --draft-model /path/to/SpaceB-Lab-Qwen3.5-4B-DFlash2 \
  --language-only \
  --port 11438 \
  --max-context 16384 \
  --max-memory 8192M \
  --kv-format int8
```
---

## API Endpoints

When running (`http://127.0.0.1:8080`), Synapse exposes the upstream Splash HTTP server ([`server/server.py`](server/server.py)):
- `GET /ready` (`{"status":"ready"}`) & `GET /status`
- `GET /v1/models`
- **OpenAI:** `POST /v1/chat/completions`, `POST /v1/responses`, `POST /v1/chat/completions/count_tokens`
- **Anthropic:** `POST /v1/messages`, `POST /v1/messages/count_tokens`

```zsh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-hybrid",
    "messages": [{"role": "user", "content": "Explain speculative decoding in one sentence."}]
  }'
```

*(By default `scripts/serve_hybrid.sh` passes `--served-model-name qwen4-35b-hybrid --announce-served-name`, so `/v1/models` lists both `qwen4-35b-hybrid` and `unsloth/Qwen4-35B-A3B-GGUF:Hybrid-IQ2NonExpQ4Early4` pointing to the same loaded model.)*

---

## Supported Architectures & Documentation

Synapse retains Splash's full multi-family support (`Qwen4-35B-A3B`, `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, `Qwen3.5-122B-A10B`, `Qwen3.5-4B`, `Qwen3.8-Flash-Next`, `Flint`, `Inkling-2-Mini`, `Muse-Glimmer-1.5`) across GGUF and MLX formats (`affine 2–8 bit`, `mxfp4`, `mxfp8`, `nvfp4`).

See [`docs/README.md`](docs/README.md) for upstream architecture, API details, and testing documentation.

---

## Attribution & License

- **Built on [Splash](https://github.com/incoai/splash)** (v1.8.2) by incoai — core Metal inference engine, DFlash2 speculative decoding, memory planner, and HTTP server.
- Licensed under **[Apache-2.0](LICENSE)**. GGUF kernels include MIT-licensed material from `llama.cpp`; see [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES). Model weights retain their respective upstream licenses (Qwen / Unsloth).
