# Notices

This repository is licensed under the Apache License 2.0 (`LICENSE`).

## vLLM

`overlay/` and `patches/` contain modified and new files derived from [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0, copyright the vLLM contributors), targeting vLLM `0.1.dev25855+g7cb5dae22` (`vllm/vllm-openai:inkling-2-mini`, manifest digest `sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e` / ARM64 `sha256:ecdf0ccc663d86332459f5a50a38c30861a5079bc3924aa08fdc657ef10dd648`):

- `overlay/eagle3_utils.py` (`patches/v1_worker_gpu_spec_decode_eagle_eagle3_utils.py.diff`): **modified**. Preserves Inkling-2-Mini's 0-indexed layer-visit `target_layer_ids` (`[5, 23, 41, 48]`) instead of applying DFlash's `+1` shift.
- `overlay/moe_sm120.py`: **modified**. Adds native Blackwell MXFP8 block-scaled MMA (`tl.dot_scaled(..., "e4m3")`) for layers 20–23 (`INKLING2_MXFP8_NATIVE`).
- `overlay/attention.py`, `overlay/attention_sm90.py`: **modified**. Adds lossless visit-47 K/V-only fast path (`INKLING2_TRIM_LAST_VISIT`, inspired by [MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) Apache-2.0 patch `0020` P1(b)), plus bit-identical fused prefill `gate_sink` epilogue (`INKLING2_FUSED_GATE_SINK`) and lossless far-block attention loop adapted from [Alssndr0/inkling-2-mini-dgx-spark](https://github.com/Alssndr0/inkling-2-mini-dgx-spark) (Apache-2.0).
- `overlay/ops_attention.py`: **modified**. Overlaps partial-output loads with LSE loads in `_rel_decode_combine_kernel` (`INKLING2_SPLIT_COMBINE`, bit-identical), adapted from [platform-q-ai/inkling-mini-5090](https://github.com/platform-q-ai/inkling-mini-5090) (Apache-2.0, patch `14_split_combine_loads.py`).
- `overlay/loop.py`, `overlay/ops_loop.py`, `overlay/sconv.py`, `overlay/default_model_state.py`: **modified**. Adds lossless visit-47 prefill trim (`INKLING2_TRIM_LAST_VISIT`), plus fused 2-kernel prefill loop message controller (`INKLING2_LOOP_FUSE_MIN`) and deterministic split-K small-batch matmuls (`INKLING2_LOOP_SPLITK`) for loop-controller down projections and K/V dynamic conv taps, adapted from [Alssndr0/inkling-2-mini-dgx-spark](https://github.com/Alssndr0/inkling-2-mini-dgx-spark) (Apache-2.0).

## hashd1ve/inkling-2-mini-2x-dgx-spark

- `overlay/sxuff/gemv.py`: incorporates lossless 12-bit BF16 weight packing (`pack12` and `_gemv12_kernel`, `INKLING2_GEMV12`) from [hashd1ve/inkling-2-mini-2x-dgx-spark](https://github.com/hashd1ve/inkling-2-mini-2x-dgx-spark) (Apache-2.0, `patch/gemv12/gemv.py`), merged with `sxuff`'s SM12x tile table and extended to `M <= 32` (`MP=32`) with CUDA-graph capture safety guards.

## sxuff/inkling-2-mini-spark

The files in `overlay/sxuff/` and `patches/inkling2-gb10-dflash2.patch` / `patches/inkling2-gb10-draft-int8.patch` are taken from [sxuff/inkling-2-mini-spark](https://github.com/sxuff/inkling-2-mini-spark) (Apache-2.0):

- `overlay/sxuff/qwen3_dflash2.py`: draft-only INT4/INT8/NVFP4 weight copies (`DFLASH2_HEAD_QUANT`, `DFLASH2_BODY_QUANT`), fused convolution + residual + RMSNorm (`DFLASH2_FUSED_OPS`), fused Triton selector softcap (`POST_SOFTCAP`), target `embed_norm`.
- `overlay/sxuff/dflash_speculator.py`: skips expired sliding-window context K/V rows during long prefills (`DFLASH2_SKIP_EXPIRED_CTX`).
- `overlay/sxuff/dflash_utils.py`: shares target `embed_norm` and invokes `prepare_draft_quant()` after weight load.
- `overlay/sxuff/gemv.py`: width-tuned bit-identical SM12x BF16 GEMV tile table (`INKLING2_GEMV_TILE`), extended to `M <= 32` for wide projections `N >= 4096` (`INKLING2_GEMV_WIDE_M32`).
- `overlay/sxuff/gemv_q4.py` & `overlay/sxuff/gemv_q8.py`: Triton low-M INT4/INT8 draft-only GEMV kernels registered as custom torch ops for CUDA graph capture.
- `overlay/sxuff/dspark.py`: optional INT8 draft-only weights for the bundled DSpark fallback mode (`--dspark`).

## Models (not redistributed)

- **Default model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines Lab (Apache-2.0).
- **Optional abliterated alternative:** [`OpenUncensored/Inkling-2-Mini-Uncensored`](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored) (enabled with `--abliterated` / `--uncensored`).
- **DFlash 2 drafter:** [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) by Inco AI (Apache-2.0; [blog](https://inco.ai/blog/dflash2/), [code](https://github.com/z-lab/dflash)).
