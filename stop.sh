#!/usr/bin/env bash
set -euo pipefail

VLLM_NAME="${VLLM_NAME:-inkling-2-mini-vllm}"
ROUTER_NAME="${ROUTER_NAME:-inkling-2-mini-router}"
WORKER_HOST="${WORKER_HOST:-}"
WORKER_USER="${WORKER_USER:-$USER}"

docker rm -f "$ROUTER_NAME" >/dev/null 2>&1 && echo "✓ router stopped" || echo "· router: not running"
docker rm -f "$VLLM_NAME" >/dev/null 2>&1 && echo "✓ local vllm stopped" || echo "· local vllm: not running"

if [ -n "$WORKER_HOST" ]; then
    ssh -o BatchMode=yes "${WORKER_USER}@${WORKER_HOST}" "docker rm -f $VLLM_NAME >/dev/null 2>&1" \
        && echo "✓ worker vllm stopped ($WORKER_HOST)" || echo "· worker vllm ($WORKER_HOST): not running"
fi
