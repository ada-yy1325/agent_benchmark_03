#!/usr/bin/env python3
"""
Phase 1: Baseline re-measurement for data-parallel connector stack.

After switching from Mooncake AscendDirect to vLLM native data-parallel
connector, old numbers (288 tok/s @c=8, 26.8ms TPOT) must be re-measured.

Test plan:
  1. Single TP8+MTP spec=1  →  c=8  (4k1k)
  2. Dual  TP8+MTP spec=1  →  c=8, c=16  (4k1k)

All results saved to perf_opt/results/baseline_new/

Usage (on remote quant-test):
    python3 perf_opt/scripts/baseline_sweep.py
"""

import os, sys, json, time, subprocess, shutil, shlex

PROJECT = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test"
MODEL   = f"{PROJECT}/models/DeepSeek-V4-Flash-w8a8-npu16"
RESULTS = f"{PROJECT}/perf_opt/results/baseline_new"
TMP     = "/tmp/baseline_sweep"
BENCH   = f"{PROJECT}/perf_opt/scripts/bench_serving.py"
SVC_CTL = f"{PROJECT}/perf_opt/scripts/svc_ctl.sh"

os.makedirs(RESULTS, exist_ok=True)
os.makedirs(TMP, exist_ok=True)


# ── helpers ──────────────────────────────────────────────────────────────

def _bash(cmd, timeout=2400):
    """Run a bash command and return (exit_code, stdout, stderr)."""
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def health(port):
    """Check if a vLLM server is ready."""
    c, out, _ = _bash(f"curl -s -o /dev/null -w '%{{http_code}}' http://127.0.0.1:{port}/health 2>/dev/null")
    return out.strip() == "200"


def run_bench(port, case_id, concurrency, input_len=4096, output_len=1024, num_requests=64):
    """Run bench_serving.py and return the result JSON."""
    json_path = f"{TMP}/{case_id}.json"
    cmd = (
        f"python3 {shlex.quote(BENCH)} "
        f"--base-url http://127.0.0.1:{port}/v1 "
        f"--served-name dsv4 "
        f"--model-dir {shlex.quote(MODEL)} "
        f"--input-len {input_len} --output-len {output_len} "
        f"--concurrency {concurrency} --num-requests {num_requests} "
        f"--case-id {case_id} --out {shlex.quote(json_path)} "
        f"--npu-stats {shlex.quote(TMP)}/{case_id}_npu.csv"
    )
    print(f"  [{case_id}] Running: concurrency={concurrency} requests={num_requests}", flush=True)
    code, stdout, stderr = _bash(cmd, timeout=600)
    if code != 0:
        print(f"  [{case_id}] ERROR: exit={code}\nSTDERR: {stderr[-500:]}", flush=True)
        return None
    try:
        with open(json_path) as f:
            return json.load(f)
    except Exception as e:
        print(f"  [{case_id}] Failed to read JSON: {e}", flush=True)
        return None
def format_row(r):
    """Extract key metrics from bench result JSON."""
    if r is None:
        return dict(TTFT_p50="FAIL", TTFT_p90="FAIL", TPOT_p50="FAIL", TPOT_p90="FAIL",
                    throughput="FAIL", total_time="FAIL")
    return dict(
        TTFT_p50=  r.get("ttft_ms", {}).get("p50", -1),
        TTFT_p90=  r.get("ttft_ms", {}).get("p90", -1),
        TPOT_p50=  r.get("tpot_ms", {}).get("p50", -1),
        TPOT_p90=  r.get("tpot_ms", {}).get("p90", -1),
        throughput= r.get("output_tokens_per_s", -1),
        total_time= r.get("wall_time_s", -1),
    )


# ── main ─────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("PHASE 1: BASELINE RE-MEASUREMENT")
    print("  Stack: data-parallel connector (vLLM 0.23 Ascend)")
    print("  Model: DeepSeek-V4-Flash W8A8-NPU16")
    print("  Load:  4k input / 1k output, random tokens")
    print("=" * 70)

    log_lines = []

    # ─── Step 1: Single TP8 ──────────────────────────────────────────────
    print("\n" + "-" * 70)
    print("STEP 1: Single TP8+MTP spec=1 (NPU 0-7, :8000)")
    print("-" * 70)

    _bash(f"bash {shlex.quote(SVC_CTL)} down", timeout=30)
    time.sleep(2)

    print("  Launching via svc_ctl.sh up_single...", flush=True)
    code, out, err = _bash(f"bash {shlex.quote(SVC_CTL)} up_single", timeout=1200)
    if code != 0 or not health(8000):
        print(f"  ERROR: Single server failed. code={code}\n{err[-500:]}", flush=True)
        log_lines.append("Single:c=8  FAIL (startup)")
    else:
        print("  Single server healthy on :8000", flush=True)
        run_bench(8000, "single_warmup", 4, num_requests=16)
        time.sleep(5)

        print("  Running SINGLE c=8 (4k1k, 64 req)...", flush=True)
        r = run_bench(8000, "single_baseline_c08", 8, num_requests=64)
        row = format_row(r)
        print(f"  -> TPOT p90={row['TPOT_p90']}ms  TTFT p90={row['TTFT_p90']}ms  thr={row['throughput']}tok/s", flush=True)
        log_lines.append(
            f"Single:c=8  TPOT_p90={row['TPOT_p90']}ms  TTFT_p90={row['TTFT_p90']}ms  thr={row['throughput']}tok/s"
        )
        if r:
            with open(f"{RESULTS}/single_c08.json", "w") as f:
                json.dump(r, f, indent=2)

    _bash(f"bash {shlex.quote(SVC_CTL)} down", timeout=30)
    time.sleep(5)

    # ─── Step 2: Dual TP8 ────────────────────────────────────────────────
    print("\n" + "-" * 70)
    print("STEP 2: Dual TP8+MTP spec=1 (NPU 0-7:8000 + 8-15:8001)")
    print("-" * 70)

    print("  Launching via svc_ctl.sh up_dual...", flush=True)
    code, out, err = _bash(f"bash {shlex.quote(SVC_CTL)} up_dual", timeout=1800)
    if code != 0 or not health(8000) or not health(8001):
        print(f"  ERROR: Dual servers failed. code={code}", flush=True)
        log_lines.append("Dual:c=8   FAIL (startup)")
        log_lines.append("Dual:c=16  FAIL (startup)")
    else:
        print("  Dual servers healthy on :8000 + :8001", flush=True)
        run_bench(8000, "dual_warmup_a", 4, num_requests=16)
        run_bench(8001, "dual_warmup_b", 4, num_requests=16)
        time.sleep(5)

        # Dual c=8 (4 per server, total 8)
        print("  Running DUAL c=8 (4/svr, 32 req/svr)...", flush=True)
        ra = run_bench(8000, "dual_baseline_c08_a", 4, num_requests=32)
        rb = run_bench(8001, "dual_baseline_c08_b", 4, num_requests=32)
        ra_r = format_row(ra); rb_r = format_row(rb)
        thr = (ra_r.get("throughput", 0) or 0) + (rb_r.get("throughput", 0) or 0)
        tpot = max(ra_r.get("TPOT_p90", 0) or 0, rb_r.get("TPOT_p90", 0) or 0)
        ttft = max(ra_r.get("TTFT_p90", 0) or 0, rb_r.get("TTFT_p90", 0) or 0)
        print(f"  -> COMBINED TPOT_p90={tpot}ms  TTFT_p90={ttft}ms  thr={thr}tok/s", flush=True)
        log_lines.append(f"Dual:c=8   TPOT_p90={tpot}ms  TTFT_p90={ttft}ms  thr={thr}tok/s")
        if ra: json.dump(ra, open(f"{RESULTS}/dual_c08_a.json", "w"), indent=2)
        if rb: json.dump(rb, open(f"{RESULTS}/dual_c08_b.json", "w"), indent=2)

        # Dual c=16 (8 per server, total 16)
        print("  Running DUAL c=16 (8/svr, 64 req/svr)...", flush=True)
        ra16 = run_bench(8000, "dual_baseline_c16_a", 8, num_requests=64)
        rb16 = run_bench(8001, "dual_baseline_c16_b", 8, num_requests=64)
        ra16_r = format_row(ra16); rb16_r = format_row(rb16)
        thr16 = (ra16_r.get("throughput", 0) or 0) + (rb16_r.get("throughput", 0) or 0)
        tpot16 = max(ra16_r.get("TPOT_p90", 0) or 0, rb16_r.get("TPOT_p90", 0) or 0)
        ttft16 = max(ra16_r.get("TTFT_p90", 0) or 0, rb16_r.get("TTFT_p90", 0) or 0)
        print(f"  -> COMBINED TPOT_p90={tpot16}ms  TTFT_p90={ttft16}ms  thr={thr16}tok/s", flush=True)
        log_lines.append(f"Dual:c=16  TPOT_p90={tpot16}ms  TTFT_p90={ttft16}ms  thr={thr16}tok/s")
        if ra16: json.dump(ra16, open(f"{RESULTS}/dual_c16_a.json", "w"), indent=2)
        if rb16: json.dump(rb16, open(f"{RESULTS}/dual_c16_b.json", "w"), indent=2)

    _bash(f"bash {shlex.quote(SVC_CTL)} down", timeout=30)

    # ─── Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 1 BASELINE SUMMARY")
    print("=" * 70)
    for line in log_lines:
        print(f"  {line}")
    print(f"\n  Results saved to: {RESULTS}/")

    # Compare with old Mooncake data
    print("\n  Comparison with OLD Mooncake stack (from logbook):")
    print("    Single c=8  old: TPOT 27.9ms, goodput 277 tok/s")
    print("    Dual   c=8  old: TPOT 25.0ms, goodput 318 tok/s")
    print("    Dual   c=16 old: TPOT 28.4ms, goodput 539 tok/s")
    print("=" * 70)


if __name__ == "__main__":
    main()