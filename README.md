# Inkling 2 Mini on DGX Spark (1× Solo or 2× DP=2)

High-throughput, lossless serving recipe for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on **1× or 2× NVIDIA DGX Spark (GB10)** using vLLM, Humming NVFP4 MoE experts, [Inco AI's DFlash 2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) block-diffusion drafter, and an optional prefix-cache-aware DP=2 router.

Serves the **official [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** checkpoint by default, with a one-flag **`--abliterated`** option for [`OpenUncensored/Inkling-2-Mini-Uncensored`](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored).

## Highlights

- **Lossless DFlash 2 draft acceleration:** Draft-only NVFP4 (block-16) LM head + hybrid (INT8 attention / NVFP4 MLP) draft body, fused DFlash 2 conv+residual+RMSNorm, fused Triton selector softcap, and expired sliding-window context K/V skipping (from [`sxuff/inkling-2-mini-spark`](https://github.com/sxuff/inkling-2-mini-spark)). Target weights are untouched—greedy outputs are byte-identical and sampled rejection is exact.
- **Native Blackwell MXFP8 MoE (`overlay/moe_sm120.py`):** Replaces software BF16 dequantization on MXFP8 layers 20–23 with Blackwell's native `tl.dot_scaled(..., "e4m3")` block-scaled tensor-core MMA (`INKLING2_MXFP8_NATIVE=1`), giving ~2.9× faster MXFP8 prefill and ~5% faster MXFP8 decode at `cos = 1.000000`.
- **Lossless last-visit prefill trimming (`overlay/loop.py`, `overlay/attention.py`, `overlay/default_model_state.py`):** Inspired by [`MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold`](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) P1(b); on intermediate prefill chunks strictly before DFlash2's 2,048-token sliding window (+16-token conv margin), visit 47 runs K/V projection + cache write only and skips unread Q/attention/MoE/final-norm (`INKLING2_TRIM_LAST_VISIT=1`).
- **Correct Inkling 2 Mini auxiliary layer indexing (`overlay/eagle3_utils.py`):** Fixes stock vLLM's off-by-one `+1` shift on DFlash `target_layer_ids` (`[5, 23, 41, 48]` instead of `(6, 24, 42, 49)`), improving draft acceptance rate.
- **Bit-identical SM12x BF16 GEMV tiles (`overlay/sxuff/gemv.py`):** Output-width-tuned tiles (`32×512` LM head, `16×512` `N≥4096`, `16×256` `N≤1024`) extended to `M≤32` for wide projections (`N≥4096`, `INKLING2_GEMV_WIDE_M32=1`) to avoid cuBLAS slowdowns at `C=3–4` without changing outputs.
- **Probabilistic drafting + native BF16 KV cache:** Uses `"draft_sample_method": "probabilistic"` (matching Inkling 2 Mini's default `temperature: 1.0`) and native BF16 KV cache for both target and drafter (~724K–730K KV tokens / **2.76× full 262K context per Spark**; `--fp8-kv` available if you want ~935K KV tokens/node).
- **4× faster warm restarts:** `--safetensors-load-strategy eager` + persistent host compile caches (`~/.cache/inkling2-mini-vllm`) cut warm engine init from ~184 s to ~46 s.
- **1× Spark out of the box, 2× Spark DP=2 with one env var:** Set `WORKER_HOST=<second-spark-ip>` to launch independent TP=1 instances on both Sparks behind a lightweight prefix-cache-aware router (`router/router.py`).

## Quick Start

### Prerequisites

- 1× or 2× NVIDIA DGX Spark (GB10) with Docker + NVIDIA Container Toolkit
- `huggingface_hub` CLI (`hf` or `huggingface-cli`) for downloading checkpoints
- ~25 GB free disk for the model + drafter, ~27 GB for the vLLM image
- For 2× Spark DP=2: passwordless SSH from head Spark to worker Spark

### 1. Clone and download models

```bash
git clone https://github.com/claidler/inkling-2-mini-dgx-spark
cd inkling-2-mini-dgx-spark

# Default: official thinkingmachines/Inkling-2-Mini + Inco AI DFlash2 drafter
./download.sh

# Or, if you want the abliterated variant instead:
./download.sh --abliterated
```

For 2× Spark DP=2, pass `WORKER_HOST` to mirror the downloads to the worker node:

```bash
WORKER_HOST=192.168.1.20 ./download.sh
# or: WORKER_HOST=192.168.1.20 ./download.sh --abliterated
```

### 2. Launch

#### Single DGX Spark (port `8000`)

```bash
# Official thinkingmachines/Inkling-2-Mini (default)
./start.sh

# Abliterated alternative (OpenUncensored/Inkling-2-Mini-Uncensored)
./start.sh --abliterated
```

#### 2× DGX Spark DP=2 with prefix-cache-aware router (port `8000`)

```bash
# Official model across 2 Sparks
WORKER_HOST=192.168.1.20 ./start.sh

# If your Sparks have a dedicated QSFP/private link for backend traffic:
WORKER_HOST=192.168.1.20 WORKER_BACKEND_HOST=192.168.100.3 ./start.sh

# Abliterated alternative across 2 Sparks
WORKER_HOST=192.168.1.20 ./start.sh --abliterated
```

`start.sh` automatically SHA-256-verifies all overlay files (and syncs them to `WORKER_HOST` in DP=2 mode) before launching.

### 3. Verify & Query

```bash
./status.sh

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "What is 17 * 24?"}],
    "reasoning_effort": "low"
  }'
```

To stop:

```bash
./stop.sh                       # single Spark
WORKER_HOST=192.168.1.20 ./stop.sh  # 2x Spark DP=2
```

## Benchmarks (single GB10 node)

Measured on one NVIDIA DGX Spark (GB10) with `vllm/vllm-openai:inkling-2-mini` (`0.1.dev25855+g7cb5dae22`), `max_model_len=262144`, `gpu_memory_utilization=0.80`, comparing stock DFlash 2 (BF16 drafter, greedy draft sampling, FP8 KV) vs this recipe (INT4 head / INT8 body draft quant, fused ops, SM12x GEMV tiles, `eagle3_utils` fix, probabilistic draft sampling, BF16 KV):

| Benchmark | Unoptimized DFlash 2 (`fp8` KV) | **This recipe (BF16 KV default)** | Delta |
|---|---:|---:|---:|
| Short code (`T=0`, 160 tok) | 71.6 tok/s | **89.1–89.4 tok/s** | **+25%** |
| Short prose (`T=0`, 160 tok) | 58.8 tok/s | **61.4–62.3 tok/s** | **+5–6%** |
| Short math (`T=0`, 160 tok) | 96.6 tok/s | **120.7–121.6 tok/s** | **+25–26%** |
| `bench_ab.py` short deterministic (`T=0`, 512 tok) | 50.1 tok/s | **69.1 tok/s** | **+38%** |
| `bench_ab.py` short sampled (`T=1.0`, 512 tok) | 44.6 tok/s | **66.1–72.7 tok/s** | **+48–63%** |
| 4 concurrent requests (`C=4`, 256 tok each) | 132.5 tok/s | **157.4–160.2 tok/s** | **+19–21%** |
| 47.5K-token cold prefill (warm JIT) | 3,182 tok/s | **3,383–3,587 tok/s** | **+6–13%** |
| 47.5K-token cold decode | 77.0 tok/s | **81.0–82.0 tok/s** | **+5–6%** |
| 47.5K-token warm multi-turn decode (3 turns) | 51.0 tok/s (0.334s TTFT) | **57.5–60.2 tok/s** (**0.274–0.278s** TTFT) | **+13–18%** |
| Warm restart (`init engine`) | 184 s | **45.7 s** | **4× faster** |

> **Note:** On the very first boot with an empty `~/.cache/inkling2-mini-vllm`, Triton/FlashInfer JIT compilation and CUDA graph capture take ~3–4 minutes. Subsequent restarts reuse the mounted cache and initialize in ~46 s.

Run the included benchmark suite yourself:

```bash
python3 bench_ab.py --url http://127.0.0.1:8000 --label my-run
```

## Options & Overrides

| Flag / Env Var | Default | Description |
|---|---|---|
| `--official` | *(default)* | Serve `thinkingmachines/Inkling-2-Mini` |
| `--abliterated` / `--uncensored` | off | Serve `OpenUncensored/Inkling-2-Mini-Uncensored` |
| `--bf16-kv` / `KV_CACHE_DTYPE=auto` | *(default)* | Native BF16 target + draft KV cache (~730K KV tokens / Spark) |
| `--fp8-kv` / `KV_CACHE_DTYPE=fp8` | off | FP8 target KV cache (~935K KV tokens / Spark; draft KV remains BF16) |
| `--dflash2` / `--dspark` | `--dflash2` | External Inco AI DFlash 2 drafter or bundled DSpark (with INT8 draft weights) |
| `WORKER_HOST` | *(unset)* | Set to worker Spark IP/hostname to enable 2× Spark DP=2 + prefix router |
| `WORKER_BACKEND_HOST` | `$WORKER_HOST` | Override worker IP used by the router (e.g. direct QSFP link IP) |
| `PORT` / `BACKEND_PORT` | `8000` / `8001` | Public endpoint port and internal DP=2 vLLM backend port |
| `UTIL` / `MAX_LEN` | `0.80` / `262144` | `--gpu-memory-utilization` and `--max-model-len` |
| `DFLASH2_HEAD_QUANT` | `nvfp4` | Draft LM head quant: `off`, `int8`, `int4_g64`, `int4_g128`, `nvfp4` |
| `DFLASH2_BODY_QUANT` | `hybrid` | Draft body quant: `off`, `int8`, `int4_g64`, `int4_g128`, `nvfp4`, `hybrid` |
| `INKLING2_MXFP8_NATIVE` | `1` | Native Blackwell `tl.dot_scaled("e4m3")` for MXFP8 layers 20–23 (`0` = stock software dequant) |
| `INKLING2_GEMV_WIDE_M32` | `1` | Extend bit-identical SM12x BF16 GEMV to `M≤32` for `N≥4096` (`0` = `M≤16`) |
| `INKLING2_TRIM_LAST_VISIT` | `1` | Lossless visit-47 KV-only fast path on intermediate prefill chunks (`0` = off) |
| `IMAGE` | `vllm/vllm-openai:inkling-2-mini` | Tested against `vllm 0.1.dev25855+g7cb5dae22` (`sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e`) |

## Prefix-Cache-Aware Router (DP=2)

In 2× Spark DP=2 mode, `router/router.py` listens on `:8000` and routes `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages` to whichever Spark holds the longest matching prefix hash in its KV cache (with automatic load spillover when a node is busy and instant failover if a node restarts). Inspect live hit rates at `http://127.0.0.1:8000/router/stats`.

## Credits & License

Apache-2.0 (`LICENSE`). See [`NOTICE.md`](NOTICE.md) for full attribution:

- **Target model:** [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (default) / [OpenUncensored](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored) (`--abliterated` option)
- **DFlash 2 drafter:** [Inco AI](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) ([blog](https://inco.ai/blog/dflash2/), [z-lab/dflash](https://github.com/z-lab/dflash))
- **GB10 draft quantization, fused ops & GEMV tile overlays:** [`sxuff/inkling-2-mini-spark`](https://github.com/sxuff/inkling-2-mini-spark)
- **Inference engine:** [vLLM](https://github.com/vllm-project/vllm)
