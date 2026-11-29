#!/usr/bin/env bash
# Inkling-2-Mini on 1x or 2x (DP=2) NVIDIA DGX Spark (GB10) with vLLM + optimized DFlash2.
#
# Quick start:
#   ./start.sh                       # 1x DGX Spark, official thinkingmachines/Inkling-2-Mini, DFlash2 + BF16 KV
#   ./start.sh --abliterated         # 1x DGX Spark, OpenUncensored/Inkling-2-Mini-Uncensored
#   WORKER_HOST=<ip> ./start.sh      # 2x DGX Spark DP=2 with prefix-cache-aware router on :8000
#
# Flags:
#   --official               Default: thinkingmachines/Inkling-2-Mini
#   --abliterated            Alternative: OpenUncensored/Inkling-2-Mini-Uncensored (alias: --uncensored)
#   --single                 Force single-node mode even if WORKER_HOST is set
#   --dflash2                Default: external Inco AI DFlash2 drafter (k=7, NVFP4 head / hybrid body)
#   --dspark                 Fallback: bundled DSpark drafter (k=7, INT8 draft weights)
#   --bf16-kv                Default: native BF16 KV cache (kv-cache-dtype=auto)
#   --fp8-kv                 Alternative: FP8 target KV cache (larger KV pool; draft KV stays BF16)
#   --head-only              DP=2: restart head vLLM container only
#   --worker-only            DP=2: restart worker vLLM container only
#   --router-only            DP=2: restart prefix-aware router container only
#
# Environment overrides:
#   MODEL=...                Override HF model repo or local path
#   SERVED_MODEL=inkling-2-mini
#   IMAGE=vllm/vllm-openai:inkling-2-mini
#   PORT=8000                Public API port (single-node vLLM or DP=2 router)
#   BACKEND_PORT=8001        Internal vLLM port in DP=2 mode
#   WORKER_HOST=             SSH host/IP of 2nd Spark to enable DP=2 mode
#   WORKER_USER=$USER        SSH user on worker Spark
#   WORKER_BACKEND_HOST=     Worker IP for router traffic (defaults to WORKER_HOST; set to QSFP IP if dual-homed)
#   WORKER_DIR=~/inkling-2-mini-dgx-spark  Remote dir for synced overlays on worker
#   DRAFT_DIR=~/models/Inkling-2-Mini-DFlash2
#   CACHE_DIR=~/.cache/inkling2-mini-vllm
#   UTIL=0.80   MAX_LEN=262144   MAX_BATCHED=8192   K=7
#   KV_CACHE_DTYPE=auto|fp8   DRAFT_KV_DTYPE=bfloat16   DRAFT_SAMPLE_METHOD=probabilistic
#   DFLASH2_HEAD_QUANT=nvfp4       DFLASH2_BODY_QUANT=hybrid  (off|int8|int4_g64|int4_g128|nvfp4|hybrid)
#   DFLASH2_SKIP_EXPIRED_CTX=1     DFLASH2_FUSED_OPS=1        INKLING2_GEMV_TILE=1
#   INKLING2_GEMV_WIDE_M32=1       INKLING2_GEMV12=1          INKLING2_MXFP8_NATIVE=1
#   INKLING2_TRIM_LAST_VISIT=1     INKLING2_FUSED_GATE_SINK=1 INKLING2_SPLIT_COMBINE=1
#   INKLING2_LOOP_FUSE_MIN=1024    INKLING2_LOOP_SPLITK=1
#   INKLING2_DRAFT_QUANT=int8      INKLING2_DRAFT_QUANT_LAYERS=1
#   SAFETENSORS_LOAD=eager         HF_OFFLINE=auto|1|0       RESTART=unless-stopped
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
IMAGE="${IMAGE:-vllm/vllm-openai:inkling-2-mini}"
ROUTER_IMAGE="${ROUTER_IMAGE:-inkling-prefix-router:local}"
MODEL="${MODEL:-thinkingmachines/Inkling-2-Mini}"
SERVED_MODEL="${SERVED_MODEL:-inkling-2-mini}"
SPEC_MODE="${SPEC_MODE:-dflash2}"
UTIL="${UTIL:-0.80}"
MAX_LEN="${MAX_LEN:-262144}"
MAX_BATCHED="${MAX_BATCHED:-8192}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-bfloat16}"
DRAFT_SAMPLE_METHOD="${DRAFT_SAMPLE_METHOD:-probabilistic}"
K="${K:-7}"
DFLASH2_HEAD_QUANT="${DFLASH2_HEAD_QUANT:-nvfp4}"
DFLASH2_BODY_QUANT="${DFLASH2_BODY_QUANT:-hybrid}"
DFLASH2_SKIP_EXPIRED_CTX="${DFLASH2_SKIP_EXPIRED_CTX:-1}"
DFLASH2_FUSED_OPS="${DFLASH2_FUSED_OPS:-1}"
INKLING2_GEMV_TILE="${INKLING2_GEMV_TILE:-1}"
INKLING2_GEMV_WIDE_M32="${INKLING2_GEMV_WIDE_M32:-1}"
INKLING2_GEMV12="${INKLING2_GEMV12:-1}"
INKLING2_MXFP8_NATIVE="${INKLING2_MXFP8_NATIVE:-1}"
INKLING2_TRIM_LAST_VISIT="${INKLING2_TRIM_LAST_VISIT:-1}"
INKLING2_FUSED_GATE_SINK="${INKLING2_FUSED_GATE_SINK:-1}"
INKLING2_SPLIT_COMBINE="${INKLING2_SPLIT_COMBINE:-1}"
INKLING2_LOOP_FUSE_MIN="${INKLING2_LOOP_FUSE_MIN:-1024}"
INKLING2_LOOP_SPLITK="${INKLING2_LOOP_SPLITK:-1}"
INKLING2_DRAFT_QUANT="${INKLING2_DRAFT_QUANT:-int8}"
INKLING2_DRAFT_QUANT_LAYERS="${INKLING2_DRAFT_QUANT_LAYERS:-1}"
SAFETENSORS_LOAD="${SAFETENSORS_LOAD:-eager}"
HF_OFFLINE="${HF_OFFLINE:-auto}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/inkling2-mini-vllm}"
DRAFT_DIR="${DRAFT_DIR:-$HOME/models/Inkling-2-Mini-DFlash2}"
OVERLAY_DIR="${OVERLAY_DIR:-$DIR/overlay}"
PORT="${PORT:-8000}"
BACKEND_PORT="${BACKEND_PORT:-8001}"
RESTART="${RESTART:-unless-stopped}"
ONLY="${ONLY:-all}"

WORKER_HOST="${WORKER_HOST:-}"
WORKER_USER="${WORKER_USER:-$USER}"
WORKER_BACKEND_HOST="${WORKER_BACKEND_HOST:-}"
WORKER_DIR="${WORKER_DIR:-\$HOME/inkling-2-mini-dgx-spark}"
FORCE_SINGLE=0

VLLM_NAME="${VLLM_NAME:-inkling-2-mini-vllm}"
ROUTER_NAME="${ROUTER_NAME:-inkling-2-mini-router}"
VL="/usr/local/lib/python3.14/dist-packages/vllm"

for arg in "$@"; do
    case "$arg" in
        --official)                 MODEL="thinkingmachines/Inkling-2-Mini" ;;
        --abliterated|--uncensored) MODEL="OpenUncensored/Inkling-2-Mini-Uncensored" ;;
        --single)                   FORCE_SINGLE=1 ;;
        --dflash2)                  SPEC_MODE="dflash2" ;;
        --dspark)                   SPEC_MODE="dspark" ;;
        --bf16-kv)                  KV_CACHE_DTYPE="auto" ;;
        --fp8-kv)                   KV_CACHE_DTYPE="fp8" ;;
        --head-only)                ONLY="head" ;;
        --worker-only)              ONLY="worker" ;;
        --router-only)              ONLY="router" ;;
        -h|--help)
            sed -n '2,38p' "$0"
            exit 0
            ;;
        *) echo "Unknown argument: $arg" >&2; exit 2 ;;
    esac
done

DP2=0
if [ "$FORCE_SINGLE" = "0" ] && [ -n "$WORKER_HOST" ]; then
    DP2=1
    WORKER_BACKEND_HOST="${WORKER_BACKEND_HOST:-$WORKER_HOST}"
fi

case "$SPEC_MODE" in
    dflash2)
        SPEC_CONFIG="{\"method\": \"dflash\", \"model\": \"/models/dflash2\", \"num_speculative_tokens\": ${K}, \"draft_sample_method\": \"${DRAFT_SAMPLE_METHOD}\", \"kv_cache_dtype\": \"${DRAFT_KV_DTYPE}\"}"
        ;;
    dspark)
        SPEC_CONFIG="{\"method\": \"dspark\", \"num_speculative_tokens\": ${K}, \"draft_sample_method\": \"${DRAFT_SAMPLE_METHOD}\"}"
        ;;
    *)
        echo "ERROR: SPEC_MODE must be 'dflash2' or 'dspark' (got '$SPEC_MODE')" >&2
        exit 2
        ;;
esac

resolve_offline_flags() {
    local model_slug="models--${MODEL//\//--}"
    if [ "$HF_OFFLINE" = "1" ]; then
        echo "1"
    elif [ "$HF_OFFLINE" = "0" ]; then
        echo "0"
    elif [ -d "$HOME/.cache/huggingface/hub/$model_slug/snapshots" ]; then
        echo "1"
    else
        echo "0"
    fi
}

verify_local_assets() {
    (cd "$OVERLAY_DIR" && sha256sum -c SHA256SUMS >/dev/null) || {
        echo "ERROR: overlay SHA-256 check failed in $OVERLAY_DIR" >&2
        exit 1
    }
    if [ "$SPEC_MODE" = "dflash2" ]; then
        [ -f "$DRAFT_DIR/model.safetensors" ] || {
            echo "ERROR: DFlash2 drafter missing in $DRAFT_DIR (run ./download.sh first)" >&2
            exit 1
        }
    fi
}

sync_worker_overlays() {
    ssh -o BatchMode=yes "${WORKER_USER}@${WORKER_HOST}" "mkdir -p ${WORKER_DIR}/overlay"
    tar -C "$OVERLAY_DIR" -cf - . | ssh -o BatchMode=yes "${WORKER_USER}@${WORKER_HOST}" \
        "tar -C ${WORKER_DIR}/overlay -xf - && cd ${WORKER_DIR}/overlay && sha256sum -c SHA256SUMS >/dev/null"
    if [ "$SPEC_MODE" = "dflash2" ]; then
        ssh -o BatchMode=yes "${WORKER_USER}@${WORKER_HOST}" "[ -f \"\$HOME/models/Inkling-2-Mini-DFlash2/model.safetensors\" ]" || {
            echo "ERROR: DFlash2 drafter missing on ${WORKER_HOST} (run WORKER_HOST=${WORKER_HOST} ./download.sh)" >&2
            exit 1
        }
    fi
}

start_head() {
    local bind_host="0.0.0.0"
    local listen_port="$PORT"
    if [ "$DP2" = "1" ]; then
        bind_host="127.0.0.1"
        listen_port="$BACKEND_PORT"
    fi

    local offline
    offline="$(resolve_offline_flags)"
    echo "Starting ${VLLM_NAME} on $(hostname) (${bind_host}:${listen_port}, model=${MODEL}, spec=${SPEC_MODE} k=${K} sample=${DRAFT_SAMPLE_METHOD} draft_kv=${DRAFT_KV_DTYPE} head=${DFLASH2_HEAD_QUANT} body=${DFLASH2_BODY_QUANT}, kv=${KV_CACHE_DTYPE}, util=${UTIL}, max_len=${MAX_LEN}, offline=${offline})..."
    mkdir -p "$CACHE_DIR"

    # GB10 unified-memory hygiene: drop clean page cache before KV pool allocation
    sync
    if sudo -n true 2>/dev/null; then
        echo 1 | sudo tee /proc/sys/vm/drop_caches >/dev/null
    fi

    local extra_args=()
    if [ "$offline" = "1" ]; then
        extra_args+=(-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1)
    fi

    if [ "$SPEC_MODE" = "dflash2" ]; then
        extra_args+=(
            -v "$DRAFT_DIR:/models/dflash2:ro"
            -v "$OVERLAY_DIR/sxuff/gemv.py:$VL/models/inkling2/nvidia/ops/gemv.py:ro"
            -v "$OVERLAY_DIR/sxuff/gemv_q8.py:$VL/models/inkling2/nvidia/ops/gemv_q8.py:ro"
            -v "$OVERLAY_DIR/sxuff/gemv_q4.py:$VL/models/inkling2/nvidia/ops/gemv_q4.py:ro"
            -v "$OVERLAY_DIR/sxuff/dflash_speculator.py:$VL/v1/worker/gpu/spec_decode/dflash/speculator.py:ro"
            -v "$OVERLAY_DIR/sxuff/dflash_utils.py:$VL/v1/worker/gpu/spec_decode/dflash/utils.py:ro"
            -v "$OVERLAY_DIR/sxuff/qwen3_dflash2.py:$VL/model_executor/models/qwen3_dflash2.py:ro"
            -v "$OVERLAY_DIR/eagle3_utils.py:$VL/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py:ro"
            -v "$OVERLAY_DIR/moe_sm120.py:$VL/models/inkling2/nvidia/ops/moe_sm120.py:ro"
            -v "$OVERLAY_DIR/attention.py:$VL/models/inkling2/nvidia/attention.py:ro"
            -v "$OVERLAY_DIR/attention_sm90.py:$VL/models/inkling2/nvidia/ops/attention_sm90.py:ro"
            -v "$OVERLAY_DIR/ops_attention.py:$VL/models/inkling2/nvidia/ops/attention.py:ro"
            -v "$OVERLAY_DIR/loop.py:$VL/models/inkling2/nvidia/loop.py:ro"
            -v "$OVERLAY_DIR/ops_loop.py:$VL/models/inkling2/nvidia/ops/loop.py:ro"
            -v "$OVERLAY_DIR/sconv.py:$VL/models/inkling2/nvidia/sconv.py:ro"
            -v "$OVERLAY_DIR/default_model_state.py:$VL/v1/worker/gpu/model_states/default.py:ro"
            -e "DFLASH2_HEAD_QUANT=$DFLASH2_HEAD_QUANT"
            -e "DFLASH2_BODY_QUANT=$DFLASH2_BODY_QUANT"
            -e "DFLASH2_SKIP_EXPIRED_CTX=$DFLASH2_SKIP_EXPIRED_CTX"
            -e "DFLASH2_FUSED_OPS=$DFLASH2_FUSED_OPS"
            -e "INKLING2_GEMV_TILE=$INKLING2_GEMV_TILE"
            -e "INKLING2_GEMV_WIDE_M32=$INKLING2_GEMV_WIDE_M32"
            -e "INKLING2_GEMV12=$INKLING2_GEMV12"
            -e "INKLING2_MXFP8_NATIVE=$INKLING2_MXFP8_NATIVE"
            -e "INKLING2_TRIM_LAST_VISIT=$INKLING2_TRIM_LAST_VISIT"
            -e "INKLING2_FUSED_GATE_SINK=$INKLING2_FUSED_GATE_SINK"
            -e "INKLING2_SPLIT_COMBINE=$INKLING2_SPLIT_COMBINE"
            -e "INKLING2_LOOP_FUSE_MIN=$INKLING2_LOOP_FUSE_MIN"
            -e "INKLING2_LOOP_SPLITK=$INKLING2_LOOP_SPLITK"
        )
    else
        extra_args+=(
            -v "$OVERLAY_DIR/sxuff/gemv.py:$VL/models/inkling2/nvidia/ops/gemv.py:ro"
            -v "$OVERLAY_DIR/sxuff/gemv_q8.py:$VL/models/inkling2/nvidia/ops/gemv_q8.py:ro"
            -v "$OVERLAY_DIR/sxuff/dspark.py:$VL/models/inkling2/nvidia/dspark.py:ro"
            -v "$OVERLAY_DIR/moe_sm120.py:$VL/models/inkling2/nvidia/ops/moe_sm120.py:ro"
            -v "$OVERLAY_DIR/attention.py:$VL/models/inkling2/nvidia/attention.py:ro"
            -v "$OVERLAY_DIR/attention_sm90.py:$VL/models/inkling2/nvidia/ops/attention_sm90.py:ro"
            -v "$OVERLAY_DIR/ops_attention.py:$VL/models/inkling2/nvidia/ops/attention.py:ro"
            -v "$OVERLAY_DIR/loop.py:$VL/models/inkling2/nvidia/loop.py:ro"
            -v "$OVERLAY_DIR/ops_loop.py:$VL/models/inkling2/nvidia/ops/loop.py:ro"
            -v "$OVERLAY_DIR/sconv.py:$VL/models/inkling2/nvidia/sconv.py:ro"
            -e "INKLING2_DRAFT_QUANT=$INKLING2_DRAFT_QUANT"
            -e "INKLING2_DRAFT_QUANT_LAYERS=$INKLING2_DRAFT_QUANT_LAYERS"
            -e "INKLING2_GEMV_TILE=$INKLING2_GEMV_TILE"
            -e "INKLING2_GEMV_WIDE_M32=$INKLING2_GEMV_WIDE_M32"
            -e "INKLING2_GEMV12=$INKLING2_GEMV12"
            -e "INKLING2_MXFP8_NATIVE=$INKLING2_MXFP8_NATIVE"
            -e "INKLING2_FUSED_GATE_SINK=$INKLING2_FUSED_GATE_SINK"
            -e "INKLING2_SPLIT_COMBINE=$INKLING2_SPLIT_COMBINE"
            -e "INKLING2_LOOP_FUSE_MIN=$INKLING2_LOOP_FUSE_MIN"
            -e "INKLING2_LOOP_SPLITK=$INKLING2_LOOP_SPLITK"
        )
    fi

    docker rm -f "$VLLM_NAME" >/dev/null 2>&1 || true
    docker run -d --name "$VLLM_NAME" \
        --gpus all --ipc=host --network=host \
        --restart "$RESTART" \
        -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
        -v "$CACHE_DIR:/cache" \
        -e XDG_CACHE_HOME=/cache \
        -e HF_HOME=/root/.cache/huggingface \
        -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
        -e TRITON_CACHE_DIR=/cache/triton \
        -e CUDA_CACHE_PATH=/cache/cuda \
        -e FLASHINFER_WORKSPACE_BASE=/cache \
        -e VLLM_CACHE_ROOT=/cache/vllm \
        "${extra_args[@]}" \
        "$IMAGE" \
        "$MODEL" \
        --served-model-name "$SERVED_MODEL" \
        --tensor-parallel-size 1 \
        --max-model-len "$MAX_LEN" \
        --max-num-batched-tokens "$MAX_BATCHED" \
        --kv-cache-dtype "$KV_CACHE_DTYPE" \
        --gpu-memory-utilization "$UTIL" \
        --safetensors-load-strategy "$SAFETENSORS_LOAD" \
        --enable-auto-tool-choice \
        --tool-call-parser inkling \
        --reasoning-parser inkling \
        --moe-backend humming \
        --speculative-config "$SPEC_CONFIG" \
        --host "$bind_host" \
        --port "$listen_port"
}

start_worker() {
    sync_worker_overlays
    echo "Starting ${VLLM_NAME} on ${WORKER_HOST} (0.0.0.0:${BACKEND_PORT}, model=${MODEL}, spec=${SPEC_MODE} k=${K}, kv=${KV_CACHE_DTYPE})..."

    local remote_extra=""
    if [ "$SPEC_MODE" = "dflash2" ]; then
        remote_extra="-v \"\$HOME/models/Inkling-2-Mini-DFlash2:/models/dflash2:ro\" \
            -v \"${WORKER_DIR}/overlay/sxuff/gemv.py:${VL}/models/inkling2/nvidia/ops/gemv.py:ro\" \
            -v \"${WORKER_DIR}/overlay/sxuff/gemv_q8.py:${VL}/models/inkling2/nvidia/ops/gemv_q8.py:ro\" \
            -v \"${WORKER_DIR}/overlay/sxuff/gemv_q4.py:${VL}/models/inkling2/nvidia/ops/gemv_q4.py:ro\" \
            -v \"${WORKER_DIR}/overlay/sxuff/dflash_speculator.py:${VL}/v1/worker/gpu/spec_decode/dflash/speculator.py:ro\" \
            -v \"${WORKER_DIR}/overlay/sxuff/dflash_utils.py:${VL}/v1/worker/gpu/spec_decode/dflash/utils.py:ro\" \
            -v \"${WORKER_DIR}/overlay/sxuff/qwen3_dflash2.py:${VL}/model_executor/models/qwen3_dflash2.py:ro\" \
            -v \"${WORKER_DIR}/overlay/eagle3_utils.py:${VL}/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py:ro\" \
            -v \"${WORKER_DIR}/overlay/moe_sm120.py:${VL}/models/inkling2/nvidia/ops/moe_sm120.py:ro\" \
            -v \"${WORKER_DIR}/overlay/attention.py:${VL}/models/inkling2/nvidia/attention.py:ro\" \
            -v \"${WORKER_DIR}/overlay/attention_sm90.py:${VL}/models/inkling2/nvidia/ops/attention_sm90.py:ro\" \
            -v \"${WORKER_DIR}/overlay/ops_attention.py:${VL}/models/inkling2/nvidia/ops/attention.py:ro\" \
            -v \"${WORKER_DIR}/overlay/loop.py:${VL}/models/inkling2/nvidia/loop.py:ro\" \
            -v \"${WORKER_DIR}/overlay/ops_loop.py:${VL}/models/inkling2/nvidia/ops/loop.py:ro\" \
            -v \"${WORKER_DIR}/overlay/sconv.py:${VL}/models/inkling2/nvidia/sconv.py:ro\" \
            -v \"${WORKER_DIR}/overlay/default_model_state.py:${VL}/v1/worker/gpu/model_states/default.py:ro\" \
            -e DFLASH2_HEAD_QUANT=${DFLASH2_HEAD_QUANT} \
            -e DFLASH2_BODY_QUANT=${DFLASH2_BODY_QUANT} \
            -e DFLASH2_SKIP_EXPIRED_CTX=${DFLASH2_SKIP_EXPIRED_CTX} \
            -e DFLASH2_FUSED_OPS=${DFLASH2_FUSED_OPS} \
            -e INKLING2_GEMV_TILE=${INKLING2_GEMV_TILE} \
            -e INKLING2_GEMV_WIDE_M32=${INKLING2_GEMV_WIDE_M32} \
            -e INKLING2_GEMV12=${INKLING2_GEMV12} \
            -e INKLING2_MXFP8_NATIVE=${INKLING2_MXFP8_NATIVE} \
            -e INKLING2_TRIM_LAST_VISIT=${INKLING2_TRIM_LAST_VISIT} \
            -e INKLING2_FUSED_GATE_SINK=${INKLING2_FUSED_GATE_SINK} \
            -e INKLING2_SPLIT_COMBINE=${INKLING2_SPLIT_COMBINE} \
            -e INKLING2_LOOP_FUSE_MIN=${INKLING2_LOOP_FUSE_MIN} \
            -e INKLING2_LOOP_SPLITK=${INKLING2_LOOP_SPLITK}"
    else
        remote_extra="-v \"${WORKER_DIR}/overlay/sxuff/gemv.py:${VL}/models/inkling2/nvidia/ops/gemv.py:ro\" \
            -v \"${WORKER_DIR}/overlay/sxuff/gemv_q8.py:${VL}/models/inkling2/nvidia/ops/gemv_q8.py:ro\" \
            -v \"${WORKER_DIR}/overlay/sxuff/dspark.py:${VL}/models/inkling2/nvidia/dspark.py:ro\" \
            -v \"${WORKER_DIR}/overlay/moe_sm120.py:${VL}/models/inkling2/nvidia/ops/moe_sm120.py:ro\" \
            -v \"${WORKER_DIR}/overlay/attention.py:${VL}/models/inkling2/nvidia/attention.py:ro\" \
            -v \"${WORKER_DIR}/overlay/attention_sm90.py:${VL}/models/inkling2/nvidia/ops/attention_sm90.py:ro\" \
            -v \"${WORKER_DIR}/overlay/ops_attention.py:${VL}/models/inkling2/nvidia/ops/attention.py:ro\" \
            -v \"${WORKER_DIR}/overlay/loop.py:${VL}/models/inkling2/nvidia/loop.py:ro\" \
            -v \"${WORKER_DIR}/overlay/ops_loop.py:${VL}/models/inkling2/nvidia/ops/loop.py:ro\" \
            -v \"${WORKER_DIR}/overlay/sconv.py:${VL}/models/inkling2/nvidia/sconv.py:ro\" \
            -e INKLING2_DRAFT_QUANT=${INKLING2_DRAFT_QUANT} \
            -e INKLING2_DRAFT_QUANT_LAYERS=${INKLING2_DRAFT_QUANT_LAYERS} \
            -e INKLING2_GEMV_TILE=${INKLING2_GEMV_TILE} \
            -e INKLING2_GEMV_WIDE_M32=${INKLING2_GEMV_WIDE_M32} \
            -e INKLING2_GEMV12=${INKLING2_GEMV12} \
            -e INKLING2_MXFP8_NATIVE=${INKLING2_MXFP8_NATIVE} \
            -e INKLING2_FUSED_GATE_SINK=${INKLING2_FUSED_GATE_SINK} \
            -e INKLING2_SPLIT_COMBINE=${INKLING2_SPLIT_COMBINE} \
            -e INKLING2_LOOP_FUSE_MIN=${INKLING2_LOOP_FUSE_MIN} \
            -e INKLING2_LOOP_SPLITK=${INKLING2_LOOP_SPLITK}"
    fi

    local model_slug="models--${MODEL//\//--}"
    ssh -o BatchMode=yes "${WORKER_USER}@${WORKER_HOST}" "
        mkdir -p \"\$HOME/.cache/inkling2-mini-vllm\"
        sync
        if sudo -n true 2>/dev/null; then echo 1 | sudo tee /proc/sys/vm/drop_caches >/dev/null; fi
        OFFLINE_ENV=\"\"
        if [ \"${HF_OFFLINE}\" = \"1\" ] || ([ \"${HF_OFFLINE}\" = \"auto\" ] && [ -d \"\$HOME/.cache/huggingface/hub/${model_slug}/snapshots\" ]); then
            OFFLINE_ENV=\"-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1\"
        fi
        docker rm -f ${VLLM_NAME} >/dev/null 2>&1 || true
        docker run -d --name ${VLLM_NAME} \
            --gpus all --ipc=host --network=host \
            --restart ${RESTART} \
            -v \"\$HOME/.cache/huggingface:/root/.cache/huggingface\" \
            -v \"\$HOME/.cache/inkling2-mini-vllm:/cache\" \
            -e XDG_CACHE_HOME=/cache \
            -e HF_HOME=/root/.cache/huggingface \
            -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
            -e TRITON_CACHE_DIR=/cache/triton \
            -e CUDA_CACHE_PATH=/cache/cuda \
            -e FLASHINFER_WORKSPACE_BASE=/cache \
            -e VLLM_CACHE_ROOT=/cache/vllm \
            \$OFFLINE_ENV \
            ${remote_extra} \
            ${IMAGE} \
            ${MODEL} \
            --served-model-name ${SERVED_MODEL} \
            --tensor-parallel-size 1 \
            --max-model-len ${MAX_LEN} \
            --max-num-batched-tokens ${MAX_BATCHED} \
            --kv-cache-dtype ${KV_CACHE_DTYPE} \
            --gpu-memory-utilization ${UTIL} \
            --safetensors-load-strategy ${SAFETENSORS_LOAD} \
            --enable-auto-tool-choice \
            --tool-call-parser inkling \
            --reasoning-parser inkling \
            --moe-backend humming \
            --speculative-config '${SPEC_CONFIG}' \
            --host 0.0.0.0 \
            --port ${BACKEND_PORT}
    "
}

start_router() {
    local backends="http://127.0.0.1:${BACKEND_PORT},http://${WORKER_BACKEND_HOST}:${BACKEND_PORT}"
    echo "Starting ${ROUTER_NAME} (prefix-aware DP=2 on 0.0.0.0:${PORT} -> ${backends})..."
    docker rm -f "$ROUTER_NAME" >/dev/null 2>&1 || true
    if ! docker image inspect "$ROUTER_IMAGE" >/dev/null 2>&1; then
        docker build -t "$ROUTER_IMAGE" -f "$DIR/router/Dockerfile.router" "$DIR/router"
    fi
    docker run -d --name "$ROUTER_NAME" \
        --network=host \
        --restart "$RESTART" \
        -e LISTEN_PORT="$PORT" \
        -e BACKENDS="$backends" \
        -v "$DIR/router/router.py:/app/router.py:ro" \
        "$ROUTER_IMAGE"
}

verify_local_assets

if [ "$DP2" = "0" ]; then
    start_head
else
    case "$ONLY" in
        all)    start_head; start_worker; start_router ;;
        head)   start_head ;;
        worker) start_worker ;;
        router) start_router ;;
        *) echo "ERROR: ONLY must be all|head|worker|router (got '$ONLY')" >&2; exit 2 ;;
    esac
fi

echo ""
echo "Launched ${MODEL} (served as ${SERVED_MODEL}, mode=$([ "$DP2" = "1" ] && echo "DP=2" || echo "single"), spec=${SPEC_MODE} k=${K}, kv=${KV_CACHE_DTYPE}, port=${PORT})."
echo "Check progress with:"
echo "  docker logs -f $VLLM_NAME"
echo "  $DIR/status.sh"
