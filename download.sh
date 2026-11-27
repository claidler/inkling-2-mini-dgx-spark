#!/usr/bin/env bash
# Download Inkling-2-Mini (default: official thinkingmachines/Inkling-2-Mini)
# and the Inco AI DFlash2 drafter into local caches.
#
# Usage:
#   ./download.sh                   # official model + DFlash2 drafter
#   ./download.sh --abliterated     # OpenUncensored/Inkling-2-Mini-Uncensored + DFlash2 drafter
#   ./download.sh --draft-only      # only download the DFlash2 drafter (~0.99 GB)
#
# Optional: set WORKER_HOST (and WORKER_USER) to run the same download on a 2nd DGX Spark.
set -euo pipefail

MODEL="thinkingmachines/Inkling-2-Mini"
DRAFT_REPO="${DRAFT_REPO:-incoai/Inkling-2-Mini-DFlash2}"
DRAFT_DIR="${DRAFT_DIR:-$HOME/models/Inkling-2-Mini-DFlash2}"
DRAFT_ONLY=0
WORKER_HOST="${WORKER_HOST:-}"
WORKER_USER="${WORKER_USER:-$USER}"

for arg in "$@"; do
    case "$arg" in
        --abliterated|--uncensored) MODEL="OpenUncensored/Inkling-2-Mini-Uncensored" ;;
        --official)                 MODEL="thinkingmachines/Inkling-2-Mini" ;;
        --draft-only)               DRAFT_ONLY=1 ;;
        -h|--help)
            sed -n '2,10p' "$0"
            exit 0
            ;;
        *) echo "Unknown argument: $arg" >&2; exit 2 ;;
    esac
done

download_cmd() {
    local hf_bin=""
    if command -v hf >/dev/null 2>&1; then
        hf_bin="hf download"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        hf_bin="huggingface-cli download"
    else
        echo "ERROR: neither 'hf' nor 'huggingface-cli' found. Install with: pip install -U huggingface_hub" >&2
        exit 1
    fi

    mkdir -p "$DRAFT_DIR"
    echo "==> Downloading DFlash2 drafter ($DRAFT_REPO -> $DRAFT_DIR)..."
    $hf_bin "$DRAFT_REPO" --local-dir "$DRAFT_DIR"

    if [ "$DRAFT_ONLY" = "0" ]; then
        echo "==> Downloading target model ($MODEL -> Hugging Face cache)..."
        $hf_bin "$MODEL"
    fi
}

download_cmd

if [ -n "$WORKER_HOST" ]; then
    echo ""
    echo "==> Mirroring download on worker (${WORKER_USER}@${WORKER_HOST})..."
    ssh -o BatchMode=yes "${WORKER_USER}@${WORKER_HOST}" \
        "mkdir -p '$DRAFT_DIR' && \
         (command -v hf >/dev/null 2>&1 && HF='hf download' || HF='huggingface-cli download') && \
         \$HF '$DRAFT_REPO' --local-dir '$DRAFT_DIR' && \
         ([ '$DRAFT_ONLY' = '1' ] || \$HF '$MODEL')"
fi

echo ""
echo "Done. Launch with:"
if [ "$MODEL" = "OpenUncensored/Inkling-2-Mini-Uncensored" ]; then
    echo "  ./start.sh --abliterated"
else
    echo "  ./start.sh"
fi
