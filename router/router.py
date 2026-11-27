#!/usr/bin/env python3
"""Prefix-cache-aware DP router for 2x NVIDIA DGX Spark (vLLM OpenAI/Anthropic API)."""
import asyncio
import hashlib
import json
import os
import time
from collections import OrderedDict
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector

BACKENDS = [b.strip().rstrip("/") for b in os.environ.get("BACKENDS", "http://127.0.0.1:8001").split(",") if b.strip()]
LISTEN_HOST = os.environ.get("LISTEN_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("LISTEN_PORT", "8000"))
MAX_CACHE_ENTRIES = int(os.environ.get("MAX_CACHE_ENTRIES", "50000"))
IDLE_SPILL_THRESHOLD_CHARS = int(os.environ.get("IDLE_SPILL_THRESHOLD_CHARS", "16384"))
OVERLOAD_DIFF = int(os.environ.get("OVERLOAD_DIFF", "3"))

INFERENCE_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
}
HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
}


class PrefixCache:
    """Per-backend bounded LRU of prefix hashes -> matched char depth."""
    def __init__(self, max_entries: int):
        self.max_entries = max_entries
        self.data: OrderedDict[bytes, int] = OrderedDict()

    def get(self, key: bytes) -> int:
        val = self.data.get(key)
        if val is not None:
            self.data.move_to_end(key)
            return val
        return 0

    def put(self, key: bytes, depth: int) -> None:
        prev = self.data.get(key)
        if prev is None or depth > prev:
            self.data[key] = depth
        self.data.move_to_end(key)
        while len(self.data) > self.max_entries:
            self.data.popitem(last=False)


def _flatten_content(val) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("text") or item.get("content") or ""
                if isinstance(t, str):
                    parts.append(t)
                elif item.get("type") == "image_url":
                    url = (item.get("image_url") or {}).get("url", "")
                    parts.append(f"[img:{url[:64]}]")
                else:
                    parts.append(json.dumps(item, sort_keys=True, separators=(",", ":"))[:256])
        return "\n".join(parts)
    if isinstance(val, dict):
        return json.dumps(val, sort_keys=True, separators=(",", ":"))
    return ""


def extract_prefix_hashes(body: bytes) -> list[tuple[bytes, int]]:
    """Return list of (blake2b_16_hash, char_depth) at message and char boundaries."""
    try:
        obj = json.loads(body)
    except Exception:
        return []
    if not isinstance(obj, dict):
        return []

    segments: list[str] = []
    # Include tool schema fingerprint so tool-calling agents share prefix cleanly
    tools = obj.get("tools")
    if isinstance(tools, list) and tools:
        tool_names = ",".join(
            str((t.get("function") or t).get("name", "")) for t in tools if isinstance(t, dict)
        )
        segments.append(f"T:{tool_names}")

    # Anthropic top-level system
    if "system" in obj and obj["system"]:
        segments.append("S:" + _flatten_content(obj["system"]))

    if isinstance(obj.get("messages"), list):
        for m in obj["messages"]:
            if isinstance(m, dict):
                role = str(m.get("role", ""))
                txt = _flatten_content(m.get("content", ""))
                tc = m.get("tool_calls")
                if tc:
                    txt += "\nTC:" + json.dumps(tc, sort_keys=True, separators=(",", ":"))[:512]
                segments.append(f"M:{role}:{txt}")
    elif "input" in obj:
        inp = obj["input"]
        if isinstance(inp, list):
            for item in inp:
                segments.append("I:" + _flatten_content(item))
        else:
            segments.append("I:" + _flatten_content(inp))
    elif "prompt" in obj:
        pr = obj["prompt"]
        if isinstance(pr, list):
            segments.append("P:" + _flatten_content(pr[0] if pr else ""))
        else:
            segments.append("P:" + _flatten_content(pr))

    if not segments:
        return []

    hashes: list[tuple[bytes, int]] = []
    h = hashlib.blake2b(digest_size=16)
    total_chars = 0

    # Rolling hashes at both message boundaries AND chunk boundaries inside long messages
    boundaries = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]
    b_idx = 0

    for seg in segments:
        bseg = seg.encode("utf-8", errors="ignore")
        pos = 0
        n = len(seg)
        # Emit chunk checkpoints inside large segments (e.g., huge codebase prompt)
        while b_idx < len(boundaries) and total_chars + n >= boundaries[b_idx]:
            need = boundaries[b_idx] - total_chars
            piece = seg[pos:pos + need].encode("utf-8", errors="ignore")
            h.update(piece)
            total_chars += need
            pos += need
            hashes.append((h.digest(), total_chars))
            b_idx += 1
        if pos < n:
            h.update(seg[pos:].encode("utf-8", errors="ignore"))
            total_chars += (n - pos)
        h.update(b"\x00")
        hashes.append((h.digest(), total_chars))
    return hashes


class RouterState:
    def __init__(self, backends: list[str]):
        self.backends = backends
        n = len(backends)
        self.healthy = [True] * n
        self.inflight = [0] * n
        self.last_used = [0.0] * n
        self.req_counts = [0] * n
        self.caches = [PrefixCache(MAX_CACHE_ENTRIES) for _ in range(n)]
        self.cache_hits = 0
        self.cache_misses = 0
        self.spillovers = 0
        self.session: ClientSession | None = None

    def pick_backend(self, hashes: list[tuple[bytes, int]]) -> tuple[int, int, str]:
        healthy_idxs = [i for i, ok in enumerate(self.healthy) if ok]
        if not healthy_idxs:
            healthy_idxs = list(range(len(self.backends)))
        if len(healthy_idxs) == 1:
            idx = healthy_idxs[0]
            return idx, 0, "only-healthy"

        scores = []
        for i in healthy_idxs:
            best = 0
            c = self.caches[i]
            for key, _depth in hashes:
                d = c.get(key)
                if d > best:
                    best = d
            scores.append((best, i))
        scores.sort(key=lambda x: x[0], reverse=True)
        top_score, top_idx = scores[0]
        sec_score, sec_idx = scores[1]

        # Meaningful unique prefix hit on top_idx
        if top_score >= 256 and top_score > sec_score:
            # Find least-loaded alternative
            alt = min((i for i in healthy_idxs if i != top_idx), key=lambda i: (self.inflight[i], self.last_used[i]))
            if self.inflight[top_idx] >= self.inflight[alt] + OVERLOAD_DIFF:
                self.spillovers += 1
                return alt, top_score, "overload-spill"
            if self.inflight[top_idx] > 0 and self.inflight[alt] == 0 and top_score < IDLE_SPILL_THRESHOLD_CHARS:
                self.spillovers += 1
                return alt, top_score, "short-prefix-idle-spread"
            self.cache_hits += 1
            return top_idx, top_score, "prefix-hit"

        # Cold or tied: pick lowest inflight, tie-break LRU
        chosen = min(healthy_idxs, key=lambda i: (self.inflight[i], self.last_used[i]))
        self.cache_misses += 1
        return chosen, top_score, "cold-balance"

    def record_hashes(self, idx: int, hashes: list[tuple[bytes, int]]) -> None:
        c = self.caches[idx]
        for key, depth in hashes:
            c.put(key, depth)


async def health_loop(app: web.Application):
    st: RouterState = app["state"]
    while True:
        for i, url in enumerate(st.backends):
            try:
                async with st.session.get(f"{url}/health", timeout=ClientTimeout(total=2.5)) as resp:
                    st.healthy[i] = (resp.status == 200)
            except Exception:
                st.healthy[i] = False
        await asyncio.sleep(3.0)


async def handle_stats(request: web.Request) -> web.Response:
    st: RouterState = request.app["state"]
    return web.json_response({
        "backends": [
            {
                "url": st.backends[i],
                "healthy": st.healthy[i],
                "inflight": st.inflight[i],
                "requests": st.req_counts[i],
                "cached_prefixes": len(st.caches[i].data),
            }
            for i in range(len(st.backends))
        ],
        "prefix_hits": st.cache_hits,
        "cold_balanced": st.cache_misses,
        "spillovers": st.spillovers,
    })


async def proxy_handler(request: web.Request) -> web.StreamResponse:
    st: RouterState = request.app["state"]
    path = request.path
    qs = f"?{request.query_string}" if request.query_string else ""
    body = await request.read() if request.can_read_body else b""

    is_infer = (request.method == "POST" and path in INFERENCE_PATHS)
    hashes = extract_prefix_hashes(body) if is_infer and body else []

    if is_infer:
        idx, matched, reason = st.pick_backend(hashes)
    else:
        # Pin /metrics, /v1/models, /health to first healthy backend so counters never oscillate
        healthy_idxs = [i for i, ok in enumerate(st.healthy) if ok]
        idx = healthy_idxs[0] if healthy_idxs else 0
        matched, reason = 0, "control"

    fwd_headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in HOP_BY_HOP
    }

    # Try chosen backend; on connection error before headers, fail over once
    attempts = [idx] + [i for i in range(len(st.backends)) if i != idx and st.healthy[i]]
    last_err = None
    for b_idx in attempts:
        target_url = f"{st.backends[b_idx]}{path}{qs}"
        st.inflight[b_idx] += 1
        st.last_used[b_idx] = time.monotonic()
        st.req_counts[b_idx] += 1
        if is_infer and hashes:
            st.record_hashes(b_idx, hashes)
        try:
            async with st.session.request(
                request.method,
                target_url,
                headers=fwd_headers,
                data=body if body else None,
                timeout=ClientTimeout(total=3600, sock_connect=5),
            ) as upstream:
                resp_headers = {
                    k: v for k, v in upstream.headers.items()
                    if k.lower() not in HOP_BY_HOP
                }
                if is_infer:
                    resp_headers["X-Spark-Backend"] = str(b_idx)
                    resp_headers["X-Spark-Route"] = f"{reason}:{matched}"
                resp = web.StreamResponse(status=upstream.status, headers=resp_headers)
                await resp.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
                return resp
        except asyncio.CancelledError:
            raise
        except Exception as e:
            st.healthy[b_idx] = False
            last_err = e
        finally:
            st.inflight[b_idx] = max(0, st.inflight[b_idx] - 1)

    return web.json_response({"error": f"All backends failed: {last_err}"}, status=502)


async def on_startup(app: web.Application):
    st: RouterState = app["state"]
    conn = TCPConnector(limit=256, keepalive_timeout=60, enable_cleanup_closed=True)
    st.session = ClientSession(connector=conn, auto_decompress=False)
    app["health_task"] = asyncio.create_task(health_loop(app))


async def on_cleanup(app: web.Application):
    app["health_task"].cancel()
    try:
        await app["health_task"]
    except asyncio.CancelledError:
        pass
    await app["state"].session.close()


def main():
    app = web.Application(client_max_size=100 * 1024 * 1024)
    app["state"] = RouterState(BACKENDS)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/router/stats", handle_stats)
    app.router.add_route("*", "/{tail:.*}", proxy_handler)
    web.run_app(app, host=LISTEN_HOST, port=LISTEN_PORT, access_log=None)


if __name__ == "__main__":
    main()
