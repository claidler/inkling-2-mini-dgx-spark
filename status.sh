#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8000}"
BACKEND_PORT="${BACKEND_PORT:-8001}"
WORKER_HOST="${WORKER_HOST:-}"
WORKER_USER="${WORKER_USER:-$USER}"
WORKER_BACKEND_HOST="${WORKER_BACKEND_HOST:-$WORKER_HOST}"

echo "=== Containers ($(hostname)) ==="
docker ps --filter "name=inkling-2-mini" --format "table {{.Names}}\t{{.Status}}\t{{.Image}}"

if [ -n "$WORKER_HOST" ]; then
    echo "=== Containers ($WORKER_HOST) ==="
    ssh -o BatchMode=yes "${WORKER_USER}@${WORKER_HOST}" \
        "docker ps --filter \"name=inkling-2-mini\" --format \"table {{.Names}}\t{{.Status}}\t{{.Image}}\""
fi

echo "=== Health Checks ==="
urls=("http://127.0.0.1:${PORT}/v1/models")
if [ -n "$WORKER_HOST" ]; then
    urls=("http://127.0.0.1:${BACKEND_PORT}/v1/models" "http://${WORKER_BACKEND_HOST}:${BACKEND_PORT}/v1/models" "http://127.0.0.1:${PORT}/v1/models")
fi
for url in "${urls[@]}"; do
    if code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 "$url") && [ "$code" = "200" ]; then
        echo "✓ $url (HTTP $code)"
    else
        echo "· $url (not ready / HTTP ${code:-err})"
    fi
done

if stats=$(curl -sf --max-time 2 "http://127.0.0.1:${PORT}/router/stats" 2>/dev/null); then
    echo "=== Router Stats ==="
    echo "$stats" | python3 -m json.tool
fi
