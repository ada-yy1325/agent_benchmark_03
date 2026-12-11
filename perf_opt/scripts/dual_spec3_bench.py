#!/usr/bin/env python3
"""
Phase 3: Dual standalone spec=3 baseline (fair comparison with PD spec=3).

Per discipline clause: "PD上spec=3后,dual_mtp同参数必须重测"

Architecture:
   2 independent vLLM instances (each TP8), no P/D disaggregation.
   Client → :8000 (NPU 0-7)  or  :8001 (NPU 8-15)

Results in perf_opt/results/dual_spec3/

Usage (on remote quant-test):
    python3 perf_opt/scripts/dual_spec3_bench.py
"""

import os, sys, json, time, subprocess, shlex, signal

PROJECT = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test"
MODEL   = f"{PROJECT}/models/DeepSeek-V4-Flash-w8a8-npu16"
RESULTS = f"{PROJECT}/perf_opt/results/dual_spec3"
TMP     = "/tmp/dual_spec3_bench"
LAUNCH  = f"{PROJECT}/perf_opt/scripts/launch_standalone_mtp.py"
BENCH   = f"{PROJECT}/perf_opt/scripts/bench_serving.py"

os.makedirs(RESULTS, exist_ok=True)
os.makedirs(TMP, exist_ok=True)


def health(port):
    import urllib.request, urllib.error
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
        return r.status == 200
    except Exception:
        return False


def wait_health(port, timeout=1800):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if health(port):
            print(f"  [: {port}] HEALTHY", flush=True)
            return True
        remaining = max(0, int(deadline - time.time()))
        if remaining % 60 < 10:
            print(f"  [: {port}] ... {remaining}s", flush=True)
        time.sleep(10)
    return False


def stop_all():
    subprocess.run("pkill -f launch_standalone_mtp 2>/dev/null", shell=True)
    for port in [8000, 8001]:
        subprocess.run(
            f"ss -tlnp 2>/dev/null | grep ':{port}' | awk '{{print $NF}}' "
            f"| cut -d, -f2 | cut -d= -f2 | xargs -r kill 2>/dev/null",
            shell=True)
    time.sleep(3)


def run_bench(port, case_id, concurrency, input_len=4096, output_len=1024,
              num_requests=64):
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
    print(f"  [{case_id}] c={concurrency} n={num_requests}", flush=True)
    p = subprocess.run(["bash", "-c", cmd], capture_output=True,
                       text=True, timeout=600)
    if p.returncode != 0:
        print(f"  [{case_id}] FAIL exit={p.returncode}", flush=True)
        return None
    try:
        with open(json_path) as f:
            return json.load(f)
    except Exception:
        return None


def format_row(r):
    if r is None:
        return {"TTFT_p90": "FAIL", "TPOT_p90": "FAIL", "thr": "FAIL"}
    return {
        "TTFT_p90": r.get("ttft_ms", {}).get("p90", -1),
        "TPOT_p90": r.get("tpot_ms", {}).get("p90", -1),
        "thr": r.get("output_tokens_per_s", -1),
    }


def main():
    print("=" * 70)
    print("PHASE 3: DUAL STANDALONE SPEC=3 BENCHMARK")
    print("  2 x TP8 independent vLLM, spec=3, enforce_eager")
    print("  Load: 4k1k random tokens")
    print("=" * 70)

    stop_all()

    # Launch dual standalone with spec=3
    print("\nLaunching dual standalone (spec=3)...", flush=True)
    env = os.environ.copy()
    env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
    p_launcher = subprocess.Popen(
        ["python3", LAUNCH, "--mode", "dual", "--spec", "3"],
        stdout=open(f"{TMP}/launcher.log", "w"),
        stderr=subprocess.STDOUT,
        env=env,
    )

    if not wait_health(8000, timeout=1800):
        print("FAIL: Server 0 startup timeout", flush=True)
        p_launcher.terminate()
        sys.exit(1)
    if not wait_health(8001, timeout=1200):
        print("FAIL: Server 1 startup timeout", flush=True)
        p_launcher.terminate()
        sys.exit(1)
    print("Dual standalone spec=3: BOTH HEALTHY", flush=True)

    # Warmup
    run_bench(8000, "dual_sp3_warmup", 2, num_requests=8)
    time.sleep(3)

    # c=8 (round-robin across both servers would need a proxy; just use :8000)
    print("\nDual spec=3 c=8 (via :8000)...", flush=True)
    r8 = run_bench(8000, "dual_sp3_c08", 8, num_requests=32)
    row8 = format_row(r8)
    print(f"  -> TPOT_p90={row8['TPOT_p90']}ms TTFT_p90={row8['TTFT_p90']}ms "
          f"thr={row8['thr']}tok/s", flush=True)
    if r8:
        json.dump(r8, open(f"{RESULTS}/dual_spec3_c08.json", "w"), indent=2)

    # c=16 (via :8000, same as Phase 1 dual mode)
    print("Dual spec=3 c=16 (via :8000)...", flush=True)
    r16 = run_bench(8000, "dual_sp3_c16", 16, num_requests=64)
    row16 = format_row(r16)
    print(f"  -> TPOT_p90={row16['TPOT_p90']}ms TTFT_p90={row16['TTFT_p90']}ms "
          f"thr={row16['thr']}tok/s", flush=True)
    if r16:
        json.dump(r16, open(f"{RESULTS}/dual_spec3_c16.json", "w"), indent=2)

    p_launcher.send_signal(signal.SIGINT)
    time.sleep(3)
    stop_all()

    print("\n" + "=" * 70)
    print("PHASE 3 SUMMARY")
    print(f"  Dual spec=3 c=8:  TPOT_p90={row8['TPOT_p90']}ms  "
          f"TTFT_p90={row8['TTFT_p90']}ms  thr={row8['thr']}")
    print(f"  Dual spec=3 c=16: TPOT_p90={row16['TPOT_p90']}ms  "
          f"TTFT_p90={row16['TTFT_p90']}ms  thr={row16['thr']}")
    print(f"\n  Results: {RESULTS}/")
    print("=" * 70)


if __name__ == "__main__":
    main()