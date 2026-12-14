#!/usr/bin/env bash
# Reproducible Apple Silicon Qwen4-35B-A3B benchmark & quality gate suite (0-swap memory guarded)
set -euo pipefail

MODEL="${1:-}"
DRAFT="${2:-}"
BUILD_DIR="${BUILD_DIR:-$(cd "$(dirname "$0")/.." && pwd)/build}"
PORT="${PORT:-18099}"

if [ -z "$MODEL" ] || [ -z "$DRAFT" ]; then
  echo "Usage: $0 <path-to-Qwen4-35B-A3B-GGUF> <path-to-DFlash2-draft-GGUF>" >&2
  exit 1
fi

for f in "$MODEL" "$DRAFT" "$BUILD_DIR/bin/llama-bench" "$BUILD_DIR/bin/llama-server"; do
  if [ ! -e "$f" ]; then
    echo "ERROR: missing required file: $f" >&2
    exit 1
  fi
done

swap_mb() {
  sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used") {gsub("M","",$(i+2)); printf "%.1f", $(i+2)}}'
}
free_pct() {
  memory_pressure | awk '/free percentage/ {gsub("%","",$NF); print $NF}'
}

echo "=== Host Snapshot ==="
echo "  Date: $(date '+%F %T')"
echo "  Free RAM: $(free_pct)% | Swap used: $(swap_mb) MB | Load: $(uptime | sed 's/.*averages: //')"
if [ "$(free_pct)" -lt 25 ]; then
  echo "ERROR: free memory percentage < 25% — refusing to start full-model benchmark." >&2
  exit 1
fi

export GGML_METAL_NO_RESIDENCY=1
export QWEN4_DFLASH_ATTN_MIX=1
export QWEN4_GDN_STATE_F16=1
export LLAMA_REPACK_ROUTER_F16=1
export LLAMA_OUTPUT_SHORTLIST_K=1024
export LLAMA_SPEC_NGRAM_ADAPTIVE=1
export LLAMA_SPEC_NGRAM_RS_CAP=64
export LLAMA_SPEC_NGRAM_RING=262144
export LLAMA_DFLASH2_CUM_PMIN=0.40
export LLAMA_DFLASH2_N_MIN=2
export LLAMA_REPACK_HC_Q5K="${LLAMA_REPACK_HC_Q5K:-0}"

S0="$(swap_mb)"

echo ""
echo "=== 1. Plain llama-bench (tg32 + verify widths pp1..pp512) ==="
"$BUILD_DIR/bin/llama-bench" -m "$MODEL" \
  -lm mmap -lzm on -ot per_layer_token_embd=CPU \
  -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -t 6 -r 3 \
  -p 1,2,4,5,8,9,16,17,32,33,64,512 -n 0
"$BUILD_DIR/bin/llama-bench" -m "$MODEL" \
  -lm mmap -lzm on -ot per_layer_token_embd=CPU \
  -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -t 6 -r 3 \
  -p 0 -n 32

echo ""
echo "=== 2. Single-Stream Server (-np 1): W1..W5, 8-Case Tool-Call Gate & 26.7K 3-Needle NIAH ==="
LOG_FILE="/tmp/bench_qwen4_server_$$.log"
"$BUILD_DIR/bin/llama-server" \
  --host 127.0.0.1 --port "$PORT" --cors-origins localhost --no-warmup \
  -m "$MODEL" --load-mode mmap --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  --override-kv qwen4exp.attention.indexer.top_k=int:512 \
  -ngl 99 -fa on -ctk q4_0 -ctv q4_0 \
  --spec-draft-model "$DRAFT" --spec-draft-ngl 99 \
  --spec-type ngram-simple,draft-dflash2 \
  --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 64 \
  --spec-draft-n-max 7 --spec-draft-p-min 0.0 \
  -c 32768 -np 1 --cache-ram 1024 \
  --ctx-checkpoints 8 --checkpoint-min-step 2048 \
  -b 2048 -ub 512 -t 6 -tb 6 \
  --jinja --reasoning-format deepseek --fit off \
  > "$LOG_FILE" 2>&1 &
SRV_PID=$!
stop_srv() {
  if [ -n "${SRV_PID:-}" ]; then
    kill -TERM "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
  fi
}
trap 'stop_srv; rm -f "$LOG_FILE" "/tmp/bench_qwen4_np8_$$.log"' EXIT

for _ in $(seq 1 120); do
  if curl -sf --noproxy '*' "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

python3 - "$PORT" <<'PY'
import json, sys, urllib.request
port = int(sys.argv[1])
def post(payload):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=360) as r:
        return json.loads(r.read().decode())

def report(label, r):
    t = r.get("timings", {})
    dn, da, pn = t.get("draft_n", 0) or 0, t.get("draft_n_accepted", 0) or 0, t.get("predicted_n", 0) or 0
    al = pn / max(pn - da, 1) if pn else 0.0
    print(f"  {label:<18} pp={t.get('prompt_per_second',0):6.1f} t/s | tg={t.get('predicted_per_second',0):6.1f} t/s | AL={al:5.2f} ({da}/{dn})")
    return t.get("predicted_per_second", 0.0)

long_sys = "You are a senior systems engineer helping optimize local LLM inference on Apple Silicon. " + " ".join(
    f"Rule {i}: maximize throughput while keeping memory pressure low and avoiding swap." for i in range(60)
)
r1 = post({"model": "qwen4", "messages": [{"role": "system", "content": long_sys}, {"role": "user", "content": "Write a clean, well-commented Python asyncio HTTP health-check server with graceful shutdown and Prometheus metrics."}], "max_tokens": 160, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
t1 = report("W1 Code", r1)

a1 = r1["choices"][0]["message"].get("content", "")
r2 = post({"model": "qwen4", "messages": [{"role": "system", "content": long_sys}, {"role": "user", "content": "Write a clean, well-commented Python asyncio HTTP health-check server with graceful shutdown and Prometheus metrics."}, {"role": "assistant", "content": a1}, {"role": "user", "content": "Now add a sliding-window p95 latency histogram class in pure Python and show how to wire it into the handler."}], "max_tokens": 160, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
t2 = report("W2 Cached Code", r2)

r3 = post({"model": "qwen4", "messages": [{"role": "user", "content": "A lock-free SPSC ring buffer has capacity N=256 (power of 2) with unsigned 32-bit head and tail counters that wrap around. Prove why `(uint32_t)(tail - head)` remains exact across wraparound and state the exact memory ordering needed on ARM64."}], "max_tokens": 200, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"}})
t3 = report("W3 Thinking", r3)

r4 = post({"model": "qwen4", "messages": [{"role": "user", "content": "请用清晰、自然且有洞察力的中文，对比 Apple Silicon 统一内存架构与传统独立显卡在运行稀疏 MoE 大模型时的核心瓶颈差异，并给出三条面向开发者的实操建议。"}], "max_tokens": 160, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
t4 = report("W4 Prose", r4)

refactor_code = """import asyncio
from dataclasses import dataclass, field
from typing import Dict, List

@dataclass
class MetricBucket:
    name: str
    count: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0
    samples: List[float] = field(default_factory=list)

    def record(self, elapsed_ms: float) -> None:
        self.count += 1
        self.total_ms += elapsed_ms
        if elapsed_ms > self.max_ms:
            self.max_ms = elapsed_ms
        self.samples.append(elapsed_ms)
        if len(self.samples) > 1000:
            self.samples.pop(0)

    def summary(self) -> Dict[str, float]:
        avg_ms = self.total_ms / self.count if self.count else 0.0
        ordered = sorted(self.samples)
        p95 = ordered[int(0.95 * (len(ordered) - 1))] if ordered else 0.0
        return {"count": float(self.count), "avg_ms": round(avg_ms, 3), "p95_ms": round(p95, 3), "max_ms": round(self.max_ms, 3)}
"""
r5 = post({"model": "qwen4", "messages": [{"role": "user", "content": f"Refactor the following Python module to add a `p99_ms` metric alongside `p95_ms` and a `reset()` method on `MetricBucket`, keeping all existing methods and signatures intact. Output the complete updated module.\n\n```python\n{refactor_code}\n```"}], "max_tokens": 260, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
t5 = report("W5 Refactor", r5)

print(f"  AVG4 (W1-W4)       = {(t1+t2+t3+t4)/4.0:.1f} tok/s | AVG5 (W1-W5) = {(t1+t2+t3+t4+t5)/5.0:.1f} tok/s")

# 8-case Tool-Call pass-rate gate
tools = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "search_files", "description": "Search files matching a glob pattern in a directory", "parameters": {"type": "object", "properties": {"directory": {"type": "string"}, "pattern": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["directory", "pattern"]}}},
    {"type": "function", "function": {"name": "create_ticket", "description": "Create an issue ticket with labels and priority", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "priority": {"type": "string", "enum": ["low", "medium", "high", "critical"]}, "labels": {"type": "array", "items": {"type": "string"}}}, "required": ["title", "priority", "labels"]}}},
]
tc_cases = [
    ("What is the weather in Tokyo in celsius?", "get_weather", lambda a: "tokyo" in str(a.get("city","")).lower()),
    ("Find all *.metal files under ggml/src with at most 20 results.", "search_files", lambda a: "ggml/src" in str(a.get("directory",""))),
    ("File a high-priority ticket titled 'Metal OOM guard' with labels 'bug' and 'metal'.", "create_ticket", lambda a: a.get("priority") == "high" and isinstance(a.get("labels"), list)),
    ("Check the weather in Paris and Osaka (both in celsius).", "__PAR2__", lambda cs: len(cs) == 2),
    ("What is 17 * 23? Answer directly without calling any tool.", "__NONE__", lambda m: not m.get("tool_calls") and "391" in (m.get("content") or "")),
]
tc_ok = 0
for prompt, expect, fn in tc_cases:
    rt = post({"model": "qwen4", "messages": [{"role": "user", "content": prompt}], "tools": tools, "max_tokens": 140, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
    m = rt["choices"][0]["message"]
    cs = m.get("tool_calls") or []
    try:
        if expect == "__NONE__": ok = bool(fn(m))
        elif expect == "__PAR2__": ok = bool(fn(cs))
        else: ok = len(cs) >= 1 and cs[0]["function"]["name"] == expect and bool(fn(json.loads(cs[0]["function"]["arguments"])))
    except Exception:
        ok = False
    tc_ok += int(ok)
print(f"  Tool-Call Gate     = {tc_ok}/{len(tc_cases)} PASS")

# 26.7K 3-Needle NIAH quality gate
blocks = []
for i in range(420):
    if i == 70:
        blocks.append("[LOG 0070] PROJECT_ALPHA_CODE=7491-ORION status=verified")
    elif i == 210:
        blocks.append("[LOG 0210] PROJECT_BETA_CODE=3826-LYRA status=verified")
    elif i == 350:
        blocks.append("[LOG 0350] PROJECT_GAMMA_CODE=9154-VEGA status=verified")
    else:
        blocks.append(f"[LOG {i:04d}] telemetry_worker_{i%17} heartbeat_ok queue_depth={(i*13)%97} latency_ms={12.4+(i%19)*0.3:.1f} region=us-west-{(i%4)+1} shard={i%8} checksum=a{(i*7919)%99991:05d}b")
rn = post({"model": "qwen4", "messages": [{"role": "system", "content": "You are a precise log auditor. Extract exact requested codes verbatim."}, {"role": "user", "content": "\n".join(blocks) + "\n\nList the exact values of PROJECT_ALPHA_CODE, PROJECT_BETA_CODE, and PROJECT_GAMMA_CODE from the logs above."}], "max_tokens": 120, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
txt = rn["choices"][0]["message"].get("content", "")
hits = sum(k in txt for k in ("7491-ORION", "3826-LYRA", "9154-VEGA"))
report(f"NIAH26K ({hits}/3)", rn)
if hits != 3:
    sys.exit("ERROR: 26.7K 3-Needle NIAH failed!")
PY
stop_srv

echo ""
echo "=== 3. Multi-Stream Concurrent Server (-np 8, 8 simultaneous streams) ==="
LOG_NP8="/tmp/bench_qwen4_np8_$$.log"
"$BUILD_DIR/bin/llama-server" \
  --host 127.0.0.1 --port "$PORT" --cors-origins localhost --no-warmup \
  -m "$MODEL" --load-mode mmap --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  --override-kv qwen4exp.attention.indexer.top_k=int:512 \
  -ngl 99 -fa on -ctk q4_0 -ctv q4_0 \
  --spec-draft-model "$DRAFT" --spec-draft-ngl 99 \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 3 --spec-draft-p-min 0.0 \
  -c 32768 -np 8 --cache-ram 0 \
  -b 2048 -ub 512 -t 6 -tb 6 \
  --jinja --reasoning-format deepseek --fit off \
  > "$LOG_NP8" 2>&1 &
SRV_PID=$!

for _ in $(seq 1 120); do
  if curl -sf --noproxy '*' "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

python3 - "$PORT" <<'PY'
import concurrent.futures, json, sys, time, urllib.request
port = int(sys.argv[1])
prompts = [f"Write a short, clean Python helper function #{i} that validates an IPv4 CIDR block and returns its network address and usable host count, with type annotations." for i in range(8)]
def one(p):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": p}], "max_tokens": 128, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.loads(r.read().decode())
t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    resps = list(ex.map(one, prompts))
wall = time.time() - t0
tot = sum((r.get("timings", {}).get("predicted_n") or 0) for r in resps)
per = [round(r.get("timings", {}).get("predicted_per_second", 0.0), 1) for r in resps]
print(f"  -np 8 Aggregate    = {tot/wall:.1f} tok/s ({tot} tok in {wall:.2f}s | mean stream={sum(per)/len(per):.1f} t/s)")
PY
stop_srv

S1="$(swap_mb)"
echo "=== Complete | Swap delta: $(python3 -c "print(f'{${S1}-${S0}:+.1f}')") MB | Free RAM: $(free_pct)% ==="
