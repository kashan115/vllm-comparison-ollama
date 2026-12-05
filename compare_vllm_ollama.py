"""
Step-by-Step Comparison: vLLM vs Ollama
========================================
Measures latency, tokens/sec, and response quality
for both serving backends using the same model and prompts.

Requirements
------------
  vLLM  : running at http://localhost:8000  (OpenAI-compatible)
  Ollama: running at http://localhost:11434 (Ollama REST API)

Start vLLM (example):
  python -m vllm.entrypoints.openai.api_server \
      --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
      --port 8000

Start Ollama (example):
  ollama serve
  ollama pull tinyllama
"""

import time
import json
import statistics
import requests
from dataclasses import dataclass, field
from typing import Optional

# ─────────────────────────── Configuration ───────────────────────────────────

VLLM_URL        = "http://localhost:8000/v1/completions"
VLLM_MODEL      = "Qwen/Qwen2.5-1.5B-Instruct"

OLLAMA_URL      = "http://localhost:11434/api/generate"
OLLAMA_MODEL    = "qwen2.5:1.5b"       # must already be pulled: `ollama pull qwen2.5:1.5b`

MAX_TOKENS      = 100                  # tokens to generate per prompt
NUM_RUNS        = 3                    # repetitions per prompt (for averaging)
REQUEST_TIMEOUT = 60                   # seconds

TEST_PROMPTS = [
    "What is the capital of France?",
    "Explain quantum computing in simple terms.",
    "Write a Python function that reverses a string.",
    "What are the benefits of exercise?",
    "Summarise the plot of Romeo and Juliet in two sentences.",
]

# ─────────────────────────── Data model ──────────────────────────────────────

@dataclass
class RunResult:
    prompt:          str
    response_text:   str
    latency_s:       float          # wall-clock seconds for the full request
    tokens_out:      int            # completion tokens reported by the backend
    tokens_per_sec:  float          # tokens_out / latency_s
    error:           Optional[str] = None


@dataclass
class BenchmarkResult:
    backend:         str
    model:           str
    runs:            list[RunResult] = field(default_factory=list)

    # ── Aggregate helpers ──────────────────────────────────────────────────

    @property
    def successful_runs(self) -> list[RunResult]:
        return [r for r in self.runs if r.error is None]

    def avg_latency(self) -> float:
        vals = [r.latency_s for r in self.successful_runs]
        return statistics.mean(vals) if vals else float("nan")

    def avg_tokens_per_sec(self) -> float:
        vals = [r.tokens_per_sec for r in self.successful_runs]
        return statistics.mean(vals) if vals else float("nan")

    def p95_latency(self) -> float:
        vals = sorted(r.latency_s for r in self.successful_runs)
        if not vals:
            return float("nan")
        idx = max(0, int(len(vals) * 0.95) - 1)
        return vals[idx]

    def success_rate(self) -> float:
        if not self.runs:
            return 0.0
        return len(self.successful_runs) / len(self.runs) * 100


# ─────────────────────────── Backend callers ─────────────────────────────────

def call_vllm(prompt: str) -> RunResult:
    """Send one request to the vLLM OpenAI-compatible endpoint."""
    payload = {
        "model":      VLLM_MODEL,
        "prompt":     prompt,
        "max_tokens": MAX_TOKENS,
    }
    t0 = time.perf_counter()
    try:
        resp = requests.post(VLLM_URL, json=payload, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        latency = time.perf_counter() - t0
        data    = resp.json()
        text    = data["choices"][0]["text"].strip()
        tokens  = data["usage"]["completion_tokens"]
        return RunResult(
            prompt=prompt,
            response_text=text,
            latency_s=latency,
            tokens_out=tokens,
            tokens_per_sec=tokens / latency if latency > 0 else 0.0,
        )
    except requests.exceptions.ConnectionError:
        return RunResult(prompt=prompt, response_text="", latency_s=0,
                         tokens_out=0, tokens_per_sec=0,
                         error="ConnectionError – is vLLM running at port 8000?")
    except Exception as exc:
        return RunResult(prompt=prompt, response_text="", latency_s=0,
                         tokens_out=0, tokens_per_sec=0, error=str(exc))


def call_ollama(prompt: str) -> RunResult:
    """Send one request to the Ollama REST endpoint (non-streaming)."""
    payload = {
        "model":  OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": MAX_TOKENS},
    }
    t0 = time.perf_counter()
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        latency = time.perf_counter() - t0
        data    = resp.json()
        text    = data.get("response", "").strip()
        # Ollama reports eval_count = number of tokens generated
        tokens  = data.get("eval_count", len(text.split()))
        return RunResult(
            prompt=prompt,
            response_text=text,
            latency_s=latency,
            tokens_out=tokens,
            tokens_per_sec=tokens / latency if latency > 0 else 0.0,
        )
    except requests.exceptions.ConnectionError:
        return RunResult(prompt=prompt, response_text="", latency_s=0,
                         tokens_out=0, tokens_per_sec=0,
                         error="ConnectionError – is Ollama running at port 11434?")
    except Exception as exc:
        return RunResult(prompt=prompt, response_text="", latency_s=0,
                         tokens_out=0, tokens_per_sec=0, error=str(exc))


# ─────────────────────────── Connectivity check ───────────────────────────────

def check_server(name: str, health_url: str) -> bool:
    print(f"  Checking {name} … ", end="", flush=True)
    try:
        requests.get(health_url, timeout=5)
        print("✅ reachable")
        return True
    except Exception:
        print("❌ NOT reachable")
        return False


# ─────────────────────────── Benchmark runner ────────────────────────────────

def run_benchmark(backend_name: str, caller, model: str) -> BenchmarkResult:
    result = BenchmarkResult(backend=backend_name, model=model)
    total  = len(TEST_PROMPTS) * NUM_RUNS

    print(f"\n{'─'*60}")
    print(f"  Running {backend_name} benchmark  "
          f"({len(TEST_PROMPTS)} prompts × {NUM_RUNS} runs = {total} requests)")
    print(f"{'─'*60}")

    req_num = 0
    for prompt in TEST_PROMPTS:
        for run_idx in range(NUM_RUNS):
            req_num += 1
            short_prompt = (prompt[:40] + "…") if len(prompt) > 43 else prompt
            print(f"  [{req_num:>2}/{total}] {short_prompt:<43} ", end="", flush=True)

            run = caller(prompt)
            result.runs.append(run)

            if run.error:
                print(f"❌  {run.error}")
            else:
                print(f"✅  {run.latency_s:.2f}s  |  {run.tokens_per_sec:.1f} tok/s")

    return result


# ─────────────────────────── Pretty reporting ────────────────────────────────

DIVIDER = "=" * 72

def print_summary(vllm_res: BenchmarkResult, ollama_res: BenchmarkResult):
    print(f"\n\n{DIVIDER}")
    print("  BENCHMARK SUMMARY")
    print(DIVIDER)

    fmt = "{:<28} {:>18} {:>18}"
    print(fmt.format("Metric", f"vLLM ({VLLM_MODEL[:16]})", f"Ollama ({OLLAMA_MODEL})"))
    print("─" * 66)

    def diff_arrow(a, b, higher_is_better=True):
        if a == b:
            return "="
        if higher_is_better:
            return "▲ vLLM" if a > b else "▲ Ollama"
        else:
            return "▲ vLLM" if a < b else "▲ Ollama"

    v_lat   = vllm_res.avg_latency()
    o_lat   = ollama_res.avg_latency()
    v_tps   = vllm_res.avg_tokens_per_sec()
    o_tps   = ollama_res.avg_tokens_per_sec()
    v_p95   = vllm_res.p95_latency()
    o_p95   = ollama_res.p95_latency()
    v_sr    = vllm_res.success_rate()
    o_sr    = ollama_res.success_rate()

    print(fmt.format("Avg latency (s)",
                     f"{v_lat:.3f}",  f"{o_lat:.3f}"))
    print(fmt.format("p95 latency (s)",
                     f"{v_p95:.3f}", f"{o_p95:.3f}"))
    print(fmt.format("Avg tokens/sec",
                     f"{v_tps:.1f}",  f"{o_tps:.1f}"))
    print(fmt.format("Success rate (%)",
                     f"{v_sr:.0f}",   f"{o_sr:.0f}"))
    print(fmt.format("Total requests",
                     str(len(vllm_res.runs)), str(len(ollama_res.runs))))

    print("─" * 66)
    winner_lat = diff_arrow(v_lat,  o_lat,  higher_is_better=False)
    winner_tps = diff_arrow(v_tps,  o_tps,  higher_is_better=True)
    print(f"  Lower latency  → {winner_lat}")
    print(f"  Higher tok/s   → {winner_tps}")

    print(f"\n{DIVIDER}")
    print("  PER-PROMPT RESPONSES (first run only)")
    print(DIVIDER)

    vllm_first   = [r for r in vllm_res.runs   if vllm_res.runs.index(r)   % NUM_RUNS == 0]
    ollama_first = [r for r in ollama_res.runs  if ollama_res.runs.index(r) % NUM_RUNS == 0]

    for i, (vr, or_) in enumerate(zip(vllm_first, ollama_first), 1):
        print(f"\n  Prompt {i}: {vr.prompt}")
        print(f"  {'─'*65}")
        # vLLM response
        if vr.error:
            print(f"  [vLLM]   ERROR: {vr.error}")
        else:
            snippet = (vr.response_text[:200] + "…") if len(vr.response_text) > 200 else vr.response_text
            print(f"  [vLLM]   ({vr.latency_s:.2f}s | {vr.tokens_per_sec:.1f} tok/s)")
            print(f"           {snippet}")
        # Ollama response
        if or_.error:
            print(f"  [Ollama] ERROR: {or_.error}")
        else:
            snippet = (or_.response_text[:200] + "…") if len(or_.response_text) > 200 else or_.response_text
            print(f"  [Ollama] ({or_.latency_s:.2f}s | {or_.tokens_per_sec:.1f} tok/s)")
            print(f"           {snippet}")

    print(f"\n{DIVIDER}\n")


def save_results_json(vllm_res: BenchmarkResult, ollama_res: BenchmarkResult):
    output = {
        "vllm": {
            "backend":          vllm_res.backend,
            "model":            vllm_res.model,
            "avg_latency_s":    vllm_res.avg_latency(),
            "p95_latency_s":    vllm_res.p95_latency(),
            "avg_tokens_per_s": vllm_res.avg_tokens_per_sec(),
            "success_rate_pct": vllm_res.success_rate(),
            "runs": [
                {
                    "prompt":         r.prompt,
                    "response":       r.response_text,
                    "latency_s":      r.latency_s,
                    "tokens_out":     r.tokens_out,
                    "tokens_per_sec": r.tokens_per_sec,
                    "error":          r.error,
                }
                for r in vllm_res.runs
            ],
        },
        "ollama": {
            "backend":          ollama_res.backend,
            "model":            ollama_res.model,
            "avg_latency_s":    ollama_res.avg_latency(),
            "p95_latency_s":    ollama_res.p95_latency(),
            "avg_tokens_per_s": ollama_res.avg_tokens_per_sec(),
            "success_rate_pct": ollama_res.success_rate(),
            "runs": [
                {
                    "prompt":         r.prompt,
                    "response":       r.response_text,
                    "latency_s":      r.latency_s,
                    "tokens_out":     r.tokens_out,
                    "tokens_per_sec": r.tokens_per_sec,
                    "error":          r.error,
                }
                for r in ollama_res.runs
            ],
        },
    }
    path = "benchmark_results.json"
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Full results saved → {path}")


# ─────────────────────────── Main ────────────────────────────────────────────

def main():
    print(f"\n{DIVIDER}")
    print("  vLLM vs Ollama — Step-by-Step Benchmark")
    print(DIVIDER)
    print(f"  Model (vLLM)  : {VLLM_MODEL}")
    print(f"  Model (Ollama): {OLLAMA_MODEL}")
    print(f"  Max tokens    : {MAX_TOKENS}")
    print(f"  Runs/prompt   : {NUM_RUNS}")
    print(f"  Prompts       : {len(TEST_PROMPTS)}")

    # ── Step 1: connectivity ────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("  Step 1 – Connectivity check")
    print(f"{'─'*60}")
    vllm_ok   = check_server("vLLM",   "http://localhost:8000/health")
    ollama_ok = check_server("Ollama", "http://localhost:11434")

    if not vllm_ok and not ollama_ok:
        print("\n❌  Both servers are unreachable. Start them and re-run.\n")
        return

    # ── Step 2: warm-up (one silent request each) ───────────────────────────
    print(f"\n{'─'*60}")
    print("  Step 2 – Warm-up (one silent request per backend)")
    print(f"{'─'*60}")
    if vllm_ok:
        wr = call_vllm("Say hello.")
        print(f"  vLLM   warm-up: {'✅' if not wr.error else '❌ ' + str(wr.error)}")
    if ollama_ok:
        wr = call_ollama("Say hello.")
        print(f"  Ollama warm-up: {'✅' if not wr.error else '❌ ' + str(wr.error)}")

    # ── Step 3: benchmark ───────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("  Step 3 – Benchmark runs")
    print(f"{'─'*60}")

    vllm_res   = run_benchmark("vLLM",   call_vllm,   VLLM_MODEL)   if vllm_ok   else BenchmarkResult("vLLM",   VLLM_MODEL)
    ollama_res = run_benchmark("Ollama", call_ollama, OLLAMA_MODEL)  if ollama_ok else BenchmarkResult("Ollama", OLLAMA_MODEL)

    # ── Step 4: results ─────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("  Step 4 – Results")
    print(f"{'─'*60}")
    print_summary(vllm_res, ollama_res)

    # ── Step 5: save JSON ───────────────────────────────────────────────────
    print(f"{'─'*60}")
    print("  Step 5 – Saving results to JSON")
    print(f"{'─'*60}")
    save_results_json(vllm_res, ollama_res)


if __name__ == "__main__":
    main()
