#!/usr/bin/env python3
"""Deterministic + realistic A/B benchmark for Inkling-2-Mini + DFlash2 on DGX Spark."""
import argparse, json, re, time, urllib.request

def get_metrics(base_url):
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=10) as r:
        txt = r.read().decode()
    out = {}
    for k in [
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:inter_token_latency_seconds_sum",
        "vllm:inter_token_latency_seconds_count",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
    ]:
        m = re.search(rf"^{re.escape(k)}\{{[^}}]*\}}\s+([0-9.eE+-]+)", txt, re.M)
        out[k] = float(m.group(1)) if m else 0.0
    return out

def stream_chat(base_url, messages, max_tokens=512, reasoning_effort="low", temperature=0.0, seed=42, tools=None):
    body = {
        "model": "inkling-2-mini",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": reasoning_effort,
    }
    if tools:
        body["tools"] = tools
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    usage = None
    content_parts = []
    reasoning_parts = []
    tool_calls = []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning") or delta.get("reasoning_content")
                tc = delta.get("tool_calls")
                if c or rc or tc:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    if c: content_parts.append(c)
                    if rc: reasoning_parts.append(rc)
                    if tc: tool_calls.extend(tc)
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_time = (t_end - t_first) if t_first and t_end > t_first else 1e-6
    comp_toks = (usage or {}).get("completion_tokens", chunks)
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    decode_tps = max(comp_toks - 1, 1) / gen_time if comp_toks > 1 else comp_toks / gen_time
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft, 3),
        "decode_tps": round(decode_tps, 2),
        "wall_s": round(t_end - t0, 3),
        "text": "".join(content_parts),
        "reasoning_len": len("".join(reasoning_parts)),
        "tool_calls": len(tool_calls),
    }

def make_long_code_context(n_blocks=190, salt="v1"):
    parts = [f"# Repository Snapshot ({salt})\n"]
    for i in range(n_blocks):
        parts.append(
            f"## Module module_{i:03d}.py\n"
            f"```python\n"
            f"class Service_{i:03d}:\n"
            f"    \"\"\"Handles partition {i} routing, retry backoff, and cache invalidation ({salt}).\"\"\"\n"
            f"    def __init__(self, shard_id={i}, capacity={1024 + i * 17}):\n"
            f"        self.shard_id = shard_id\n"
            f"        self.capacity = capacity\n"
            f"        self.entries = {{}}\n"
            f"    def upsert(self, key: str, value: bytes, ttl_s: int = {60 + (i % 30)}) -> bool:\n"
            f"        if len(self.entries) >= self.capacity and key not in self.entries:\n"
            f"            oldest = next(iter(self.entries))\n"
            f"            del self.entries[oldest]\n"
            f"        self.entries[key] = (value, ttl_s)\n"
            f"        return True\n"
            f"    def checksum(self) -> int:\n"
            f"        return sum(len(v[0]) * (idx + 1) + v[1] for idx, v in enumerate(self.entries.values())) ^ {i * 2654435761 & 0xffffffff}\n"
            f"```\n"
        )
    return "\n".join(parts)

def step_stats(m0, m1):
    dd = m1["vllm:spec_decode_num_drafts_total"] - m0["vllm:spec_decode_num_drafts_total"]
    da = m1["vllm:spec_decode_num_accepted_tokens_total"] - m0["vllm:spec_decode_num_accepted_tokens_total"]
    ds = m1["vllm:inter_token_latency_seconds_sum"] - m0["vllm:inter_token_latency_seconds_sum"]
    dc = m1["vllm:inter_token_latency_seconds_count"] - m0["vllm:inter_token_latency_seconds_count"]
    acc = (1.0 + da / dd) if dd > 0 else 0.0
    ms_step = (ds / dc * 1000.0) if dc > 0 else 0.0
    return acc, ms_step

def run_suite(base_url, label, salt, check_metrics=True):
    print(f"\n================ {label} ({base_url}) ================")
    # 1. Deterministic short code decode (temp=0 -> eliminates sampling variance for kernel A/B!)
    short_prompt = "Write a clean, well-typed Python implementation of an LRU cache with TTL expiration, O(1) get/put, and unit tests using unittest."
    m0 = get_metrics(base_url) if check_metrics else None
    r_s0 = stream_chat(base_url, [{"role": "user", "content": f"[det {salt}] {short_prompt}"}], max_tokens=512, reasoning_effort="low", temperature=0.0)
    m1 = get_metrics(base_url) if check_metrics else None
    acc_s0, ms_s0 = step_stats(m0, m1) if check_metrics else (0.0, 0.0)
    print(f"  short-det(T=0):  comp={r_s0['completion_tokens']} ttft={r_s0['ttft_s']}s decode={r_s0['decode_tps']} tok/s | accept={acc_s0:.2f} step={ms_s0:.1f}ms")

    # 2. Realistic temp=1.0 short decode
    m0 = get_metrics(base_url) if check_metrics else None
    r_s1 = stream_chat(base_url, [{"role": "user", "content": f"[t1 {salt}] {short_prompt}"}], max_tokens=512, reasoning_effort="low", temperature=1.0)
    m1 = get_metrics(base_url) if check_metrics else None
    acc_s1, ms_s1 = step_stats(m0, m1) if check_metrics else (0.0, 0.0)
    print(f"  short-real(T=1): comp={r_s1['completion_tokens']} ttft={r_s1['ttft_s']}s decode={r_s1['decode_tps']} tok/s | accept={acc_s1:.2f} step={ms_s1:.1f}ms")

    # 3. Long context (~47.5k tokens) cold prefill + decode + needle accuracy (Service_142: capacity=3438, ttl_s=82)
    long_doc = make_long_code_context(n_blocks=190, salt=salt)
    msgs = [
        {"role": "system", "content": "You are a senior systems engineer reviewing a Python codebase. Be concise and exact."},
        {"role": "user", "content": long_doc + "\n\nFind module_142.py and report its exact default capacity and ttl_s, then write a short benchmark harness for Service_142."},
    ]
    m0 = get_metrics(base_url) if check_metrics else None
    r_cold = stream_chat(base_url, msgs, max_tokens=384, reasoning_effort="low", temperature=0.0)
    m1 = get_metrics(base_url) if check_metrics else None
    acc_lc, ms_lc = step_stats(m0, m1) if check_metrics else (0.0, 0.0)
    needle_ok = ("3438" in r_cold["text"]) and ("82" in r_cold["text"])
    prefill_tps = r_cold["prompt_tokens"] / max(r_cold["ttft_s"], 1e-3)
    print(f"  long-cold(47.5k): prompt={r_cold['prompt_tokens']} ttft={r_cold['ttft_s']}s ({prefill_tps:.0f} tok/s) decode={r_cold['decode_tps']} tok/s | accept={acc_lc:.2f} step={ms_lc:.1f}ms | needle_ok={needle_ok}")

    # 4. Warm multi-turn followups (3 turns)
    warm_ttfts, warm_tps = [], []
    followups = [
        "Now check module_077.py and report its exact capacity and ttl_s.",
        "Next inspect module_019.py and write a thread-safe wrapper class around Service_019 using threading.RLock.",
        "Finally inspect module_185.py and suggest 3 concrete memory optimizations for Service_185.",
    ]
    m0 = get_metrics(base_url) if check_metrics else None
    for idx, q in enumerate(followups):
        msgs.append({"role": "assistant", "content": f"Checked turn {idx}: proceeding with detailed analysis."})
        msgs.append({"role": "user", "content": q})
        rw = stream_chat(base_url, msgs, max_tokens=256, reasoning_effort="low", temperature=0.0)
        warm_ttfts.append(rw["ttft_s"])
        warm_tps.append(rw["decode_tps"])
        extra = ""
        if idx == 0:
            extra = f" | needle77_ok={('2333' in rw['text']) and ('77' in rw['text'])}"
        print(f"  long-warm t{idx+2}:    ttft={rw['ttft_s']}s decode={rw['decode_tps']} tok/s{extra}")
    m1 = get_metrics(base_url) if check_metrics else None
    acc_w, ms_w = step_stats(m0, m1) if check_metrics else (0.0, 0.0)

    # 5. Tool call sanity
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }
    }]
    rt = stream_chat(base_url, [{"role": "user", "content": "Call get_weather for Seattle."}], max_tokens=128, reasoning_effort="none", temperature=0.0, tools=tools)
    print(f"  tool-call:       ok={rt['tool_calls'] > 0} ttft={rt['ttft_s']}s")
    print(f"  SUMMARY [{label}]: short_det={r_s0['decode_tps']} ({ms_s0:.1f}ms/step, acc={acc_s0:.2f}) | "
          f"long_cold_ttft={r_cold['ttft_s']}s ({prefill_tps:.0f} p/s) long_dec={r_cold['decode_tps']} ({ms_lc:.1f}ms/step, acc={acc_lc:.2f}) | "
          f"warm_ttft={sum(warm_ttfts)/len(warm_ttfts):.3f}s warm_dec={sum(warm_tps)/len(warm_tps):.2f} ({ms_w:.1f}ms/step) | needle={needle_ok}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--salt", default=str(int(time.time())))
    ap.add_argument("--no-metrics", action="store_true")
    args = ap.parse_args()
    run_suite(args.url, args.label, args.salt, check_metrics=not args.no_metrics)
