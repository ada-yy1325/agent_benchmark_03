#!/usr/bin/env python3
"""
Phase 0: MTP spec=N acceptance-rate probe (chain-level).

Decision rules:
  expected_tokens >= 3.0 → full spec sweep
  expected_tokens 2.5~3.0 → reduced sweep (c=8,16)
  expected_tokens < 2.5   → abort spec route, go Phase 4/5

Usage (on remote quant-test):
    python3 perf_opt/scripts/phase0_accept_probe.py [--spec 3] [--report-only]

If server is already running on :8000, use --report-only to skip launch.
"""
import os, sys, json, time, subprocess, shlex, urllib.request, urllib.error

PROJECT = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test"
RESULTS = f"{PROJECT}/perf_opt/results/phase0_accept"
TMP = "/tmp/phase0_accept"
BENCH = f"{PROJECT}/perf_opt/scripts/bench_serving.py"
MODEL = f"{PROJECT}/models/DeepSeek-V4-Flash-w8a8-npu16"

os.makedirs(RESULTS, exist_ok=True)
os.makedirs(TMP, exist_ok=True)
# ── helpers ──────────────────────────────────────────────────────────────

def _bash(cmd, timeout=1800):
    p = subprocess.run(["bash", "-c", cmd],
                       capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def health(port):
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
        return r.status == 200
    except Exception:
        return False


def wait_health(port, timeout=1800):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if health(port):
            print(f"  [:{port}] HEALTHY", flush=True)
            return True
        remaining = max(0, int(deadline - time.time()))
        if remaining % 60 < 5:
            print(f"  [:{port}] ... {remaining}s", flush=True)
        time.sleep(10)
    return False


def get_metrics(port):
    """Return (draft_total, accepted_total) from /metrics."""
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10)
        text = r.read().decode()
        draft = accepted = 0.0
        for line in text.split("\n"):
            if "spec_decode_num_draft_tokens_total" in line and not line.startswith("#"):
                parts = line.split()
                if parts:
                    try:
                        draft = float(parts[-1])
                    except ValueError:
                        pass
            if "spec_decode_num_accepted_tokens_total" in line and not line.startswith("#"):
                parts = line.split()
                if parts:
                    try:
                        accepted = float(parts[-1])
                    except ValueError:
                        pass
        return draft, accepted
    except Exception as e:
        print(f"  [metrics] ERROR: {e}", flush=True)
        return 0.0, 0.0
# ── math: chain acceptance rate → per-step p ─────────────────────────────

def solve_per_step_p(global_rate, spec_N):
    """
    Given global acceptance rate and spec count N, solve for uniform
    per-step acceptance probability p.

    global_rate = (p + p² + ... + p^N) / N

    Uses binary search on p ∈ [0, 1]. Returns p.
    """
    if global_rate >= 1.0:
        return 1.0
    if global_rate <= 0.0:
        return 0.0

    def f(p_val):
        if p_val == 0:
            return 0.0
        if p_val >= 1.0:
            return 1.0
        # geometric series: p*(1-p^N)/(1-p) / N
        geom = p_val * (1 - p_val ** spec_N) / (1 - p_val)
        return geom / spec_N

    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(mid) < global_rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def expected_tokens_per_step(p, spec_N):
    """1 + sum_{i=1..N} p^i"""
    if p >= 1.0:
        return 1.0 + spec_N
    if p <= 0.0:
        return 1.0
    geom = p * (1 - p ** spec_N) / (1 - p)
    return 1.0 + geom


# ── launch server ─────────────────────────────────────────────────────────

def launch_server(spec_N=3):
    """Launch single TP8+MTP spec=N on :8000."""
    print(f"\n{'='*60}", flush=True)
    print(f"PHASE 0: Launching single TP8+MTP spec={spec_N}", flush=True)
    print(f"{'='*60}", flush=True)

    # Kill any existing vLLM processes (SAFE: use _kill_vllm.py, NOT pkill -f vllm!)
    _bash("tmux kill-session -t phase0_svc 2>/dev/null", timeout=10)
    _bash(f"python3 {PROJECT}/perf_opt/scripts/_kill_vllm.py", timeout=10)
    _bash("ss -tlnp 2>/dev/null | grep ':8000 ' | awk '{print $NF}' "
          "| cut -d, -f2 | cut -d= -f2 | xargs -r kill 2>/dev/null", timeout=5)
    time.sleep(3)

    launcher = f"{PROJECT}/perf_opt/scripts/launch_standalone_mtp.py"
    logfile = f"{TMP}/server_spec{spec_N}.log"

    launch_sh = f"""#!/bin/bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export OMP_NUM_THREADS=10
export OMP_PROC_BIND=false
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_BUFFER_POOL=4:8
export COMBINED_ENABLE=1
export ACL_OP_COMPILER_CACHE_MODE=enable
export ACL_OP_COMPILER_CACHE_DIR=/tmp/_aclopcache_phase0

echo "=== PHASE 0: spec={spec_N} ==="
python3 {shlex.quote(launcher)} --mode single --spec {spec_N} \\
    2>&1 | tee {shlex.quote(logfile)}
"""
    script_path = f"{TMP}/launch_spec{spec_N}.sh"
    with open(script_path, "w") as f:
        f.write(launch_sh)
    os.chmod(script_path, 0o755)

    print(f"  Launching tmux session 'phase0_svc'...", flush=True)
    _bash(f"tmux new-session -d -s phase0_svc "
          f"'bash {shlex.quote(script_path)}'", timeout=10)
    time.sleep(2)

    print(f"  Waiting for :8000 health (up to 30 min)...", flush=True)
    if not wait_health(8000, timeout=1800):
        print("FATAL: Server failed to start.", flush=True)
        _bash(f"tail -50 {shlex.quote(logfile)} 2>/dev/null", timeout=10)
        sys.exit(1)

    print(f"  Server healthy on :8000", flush=True)
    # Extra wait for model warmup
    print(f"  Waiting 120s for warmup...", flush=True)
    time.sleep(120)


# ── run benchmark ─────────────────────────────────────────────────────────

def run_bench(port, case_id, concurrency,
              input_len=4096, output_len=1024, num_requests=32):
    json_path = f"{TMP}/{case_id}.json"
    npu_csv = f"{TMP}/{case_id}_npu.csv"
    cmd = (
        f"python3 {shlex.quote(BENCH)} "
        f"--base-url http://127.0.0.1:{port}/v1 "
        f"--served-name dsv4 "
        f"--model-dir {shlex.quote(MODEL)} "
        f"--input-len {input_len} "
        f"--output-len {output_len} "
        f"--concurrency {concurrency} "
        f"--num-requests {num_requests} "
        f"--seed 42 "
        f"--temp 0.0 "
        f"--case-id {case_id} "
        f"--out {shlex.quote(json_path)} "
        f"--npu-stats {shlex.quote(npu_csv)}"
    )
    print(f"  bench: {case_id} (c={concurrency}, {num_requests}req)...",
          flush=True)
    t0 = time.time()
    rc, out, err = _bash(cmd, timeout=1200)
    elapsed = time.time() - t0
    if rc != 0:
        print(f"  BENCH FAILED (rc={rc})", flush=True)
        print(f"  stderr: {err[-500:]}", flush=True)
        return None, elapsed
    try:
        with open(json_path) as f:
            result = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        print(f"  WARN: Cannot read result JSON", flush=True)
        return None, elapsed
    print(f"  -> TTFT p90={result.get('ttft_p90_ms','?')}ms, "
          f"TPOT p90={result.get('tpot_p90_ms','?')}ms, "
          f"TP={result.get('tp_tok_s','?')}tok/s ({elapsed:.0f}s)", flush=True)
    return result, elapsed
# ── main ──────────────────────────────────────────────────────────────────

def main(spec_N=3, report_only=False):
    port = 8000

    if not report_only:
        launch_server(spec_N)

    # 1. Metrics BEFORE
    print("\n--- Metrics BEFORE ---", flush=True)
    draft_before, acc_before = get_metrics(port)
    print(f"  draft={draft_before:.0f}, accepted={acc_before:.0f}", flush=True)

    # 2. Run benchmark: c=4, 32 requests
    print("\n--- Running c=4 benchmark (32 req) ---", flush=True)
    case_id = f"phase0_spec{spec_N}_c4"
    result, bench_elapsed = run_bench(port, case_id, concurrency=4,
                                      num_requests=32)
    if result is None:
        print("FATAL: Benchmark failed", flush=True)
        sys.exit(1)

    # 3. Metrics AFTER
    print("\n--- Metrics AFTER ---", flush=True)
    draft_after, acc_after = get_metrics(port)
    print(f"  draft={draft_after:.0f}, accepted={acc_after:.0f}", flush=True)

    # 4. Compute acceptance
    draft_delta = draft_after - draft_before
    acc_delta = acc_after - acc_before
    print(f"\n--- Acceptance Analysis ---", flush=True)
    print(f"  Draft tokens:      {draft_delta:.0f}", flush=True)
    print(f"  Accepted tokens:   {acc_delta:.0f}", flush=True)

    if draft_delta <= 0:
        print(f"FATAL: No draft tokens - spec={spec_N} MTP not working!",
              flush=True)
        sys.exit(1)

    global_rate = acc_delta / draft_delta
    print(f"  Global accept rate: {global_rate:.4f} ({global_rate*100:.2f}%)",
          flush=True)

    # 5. Solve for per-step p & expected tokens
    p = solve_per_step_p(global_rate, spec_N)
    expected_tok = expected_tokens_per_step(p, spec_N)
    print(f"  Per-step accept p:  {p:.4f} ({p*100:.2f}%)", flush=True)
    print(f"  Expected tok/step:  {expected_tok:.2f}", flush=True)

    # 6. Verdict
    print(f"\n{'='*60}", flush=True)
    print(f"PHASE 0 VERDICT", flush=True)
    print(f"{'='*60}", flush=True)

    if expected_tok >= 3.0:
        verdict = "GO_FULL"
        advice = ">=3.0 tok/step -> Phase 2 full sweep (c=8/16/24)"
    elif expected_tok >= 2.5:
        verdict = "GO_REDUCED"
        advice = "2.5~3.0 tok/step -> Phase 2 reduced (c=8/16)"
    else:
        verdict = "ABORT_SPEC"
        advice = "<2.5 tok/step -> ABORT spec route, go Phase 4/5"

    print(f"  Expected tokens/step: {expected_tok:.2f}", flush=True)
    print(f"  Verdict: {verdict}", flush=True)
    print(f"  Advice:  {advice}", flush=True)
    print(f"{'='*60}", flush=True)

    # 7. Save summary
    summary = {
        "phase": "0-acceptance-probe",
        "spec": spec_N,
        "bench_config": {
            "concurrency": 4, "num_requests": 32,
            "input_len": 4096, "output_len": 1024,
        },
        "metrics_before": {"draft": draft_before, "accepted": acc_before},
        "metrics_after":  {"draft": draft_after, "accepted": acc_after},
        "draft_delta": draft_delta,
        "accepted_delta": acc_delta,
        "global_acceptance_rate": global_rate,
        "per_step_acceptance_p": p,
        "expected_tokens_per_step": expected_tok,
        "verdict": verdict,
        "advice": advice,
        "bench_elapsed_s": bench_elapsed,
    }
    if result:
        summary["bench_result_summary"] = {
            "ttft_p50_ms": result.get("ttft_p50_ms"),
            "ttft_p90_ms": result.get("ttft_p90_ms"),
            "tpot_p50_ms": result.get("tpot_p50_ms"),
            "tpot_p90_ms": result.get("tpot_p90_ms"),
            "tp_tok_s": result.get("tp_tok_s"),
        }

    summary_path = f"{RESULTS}/phase0_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSummary saved: {summary_path}", flush=True)

    # Compact one-liner for easy copy-paste
    print(f"\n[COPY-PASTE] PHASE0: spec={spec_N} rate={global_rate:.4f} "
          f"p={p:.4f} exp_tok={expected_tok:.2f} verdict={verdict}")

    return verdict


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Phase 0: MTP acceptance probe")
    ap.add_argument("--spec", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--report-only", action="store_true",
                    help="Skip launch, assume :8000 already running")
    args = ap.parse_args()
    main(spec_N=args.spec, report_only=args.report_only)