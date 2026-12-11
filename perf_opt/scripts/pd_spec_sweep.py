#!/usr/bin/env python3
"""
Phase 2: PD+MTP spec=1/2/3 sweep with PD proxy.

Tests PD disaggregation (1P TP8 + 1D TP8) at spec=1,2,3.
Each spec level: c=8, c=16 (4k1k).

Architecture:
  Client → Proxy(:8002) → P(:8000) prefill → D(:8001) decode

Results in perf_opt/results/pd_sweep/

Usage (on remote quant-test):
    python3 perf_opt/scripts/pd_spec_sweep.py
"""

import os, sys, json, time, subprocess, shlex, signal

PROJECT = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test"
MODEL   = f"{PROJECT}/models/DeepSeek-V4-Flash-w8a8-npu16"
RESULTS = f"{PROJECT}/perf_opt/results/pd_sweep"
TMP     = "/tmp/pd_spec_sweep"
LAUNCH  = f"{PROJECT}/perf_opt/scripts/launch_pd_dp.py"
PROXY   = f"{PROJECT}/perf_opt/scripts/pd_proxy.py"
BENCH   = f"{PROJECT}/perf_opt/scripts/bench_serving.py"

os.makedirs(RESULTS, exist_ok=True)
os.makedirs(TMP, exist_ok=True)
def run_bg(args, logfile, name, env_extra=None):
    """Launch a subprocess in background."""
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    with open(logfile, "w") as f:
        p = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f"  [{name}] PID={p.pid} log={logfile}", flush=True)
    return p


def health(port):
    """Check if HTTP server is ready."""
    import urllib.request, urllib.error
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
        return r.status == 200
    except Exception:
        return False


def wait_health(port, timeout=1800):
    """Wait for a HTTP server to become healthy."""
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
    """Kill all PD processes and proxy."""
    subprocess.run("tmux kill-session -t pd_sweep_svc 2>/dev/null", shell=True)
    subprocess.run("pkill -f launch_pd_dp 2>/dev/null", shell=True)
    subprocess.run("pkill -f pd_proxy 2>/dev/null", shell=True)
    for port in [8000, 8001, 8002]:
        subprocess.run(
            f"ss -tlnp 2>/dev/null | grep ':{port}' | awk '{{print $NF}}' "
            f"| cut -d, -f2 | cut -d= -f2 | xargs -r kill 2>/dev/null",
            shell=True)
    time.sleep(3)


def run_bench_via_proxy(port, case_id, concurrency,
                        input_len=4096, output_len=1024, num_requests=64):
    """Run bench_serving.py via proxy port."""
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
    print("PHASE 2: PD+MTP SPEC=1/2/3 SWEEP")
    print("  Arch: Client -> Proxy(:8002) -> P(:8000) -> D(:8001)")
    print("  Load: 4k1k random tokens")
    print("=" * 70)

    log_lines = []

    for spec in [1, 3]:  # spec=2 is known-broken on TP8 (cudagraph shapes: lcm(3,8)=24)
        print(f"\n{'#' * 70}")
        print(f"# PD+MTP spec={spec}")
        print(f"{'#' * 70}")

        stop_all()

        # Launch PD via launch_pd_dp.py in background
        print(f"  Launching PD (P:0-7 + D:8-15, spec={spec})...", flush=True)
        pd_env = os.environ.copy()
        pd_env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
        p_pd = subprocess.Popen(
            ["python3", LAUNCH, "--spec", str(spec)],
            stdout=open(f"{TMP}/pd_launcher_spec{spec}.log", "w"),
            stderr=subprocess.STDOUT,
            env=pd_env,
        )

        if not wait_health(8000, timeout=1800):
            print("  FAIL: P(:8000) startup timeout", flush=True)
            p_pd.send_signal(signal.SIGINT)
            log_lines.append(f"PD spec={spec}: FAIL (P startup)")
            continue
        if not wait_health(8001, timeout=1200):
            print("  FAIL: D(:8001) startup timeout", flush=True)
            p_pd.send_signal(signal.SIGINT)
            log_lines.append(f"PD spec={spec}: FAIL (D startup)")
            continue
        print(f"  PD spec={spec}: P + D BOTH HEALTHY", flush=True)

        # Start proxy
        print("  Starting PD proxy on :8002...", flush=True)
        p_proxy = subprocess.Popen(
            ["python3", PROXY,
             "--prefill-url", "http://127.0.0.1:8000",
             "--decode-url", "http://127.0.0.1:8001",
             "--port", "8002"],
            stdout=open(f"{TMP}/proxy_spec{spec}.log", "w"),
            stderr=subprocess.STDOUT,
        )
        if not wait_health(8002, timeout=60):
            print("  WARN: Proxy :8002 health check failed, continuing", flush=True)

        # Warmup
        run_bench_via_proxy(8002, f"pd_s{spec}_warmup", 2, num_requests=8)
        time.sleep(3)

        # c=8
        print(f"  PD spec={spec} c=8...", flush=True)
        r8 = run_bench_via_proxy(8002, f"pd_s{spec}_c08", 8, num_requests=32)
        row8 = format_row(r8)
        print(f"    -> TPOT_p90={row8['TPOT_p90']}ms TTFT_p90={row8['TTFT_p90']}ms "
              f"thr={row8['thr']}tok/s", flush=True)
        log_lines.append(f"PD spec={spec} c=8  TPOT_p90={row8['TPOT_p90']}ms "
                         f"TTFT_p90={row8['TTFT_p90']}ms thr={row8['thr']}")
        if r8:
            json.dump(r8, open(f"{RESULTS}/pd_spec{spec}_c08.json", "w"), indent=2)

        # c=16
        print(f"  PD spec={spec} c=16...", flush=True)
        r16 = run_bench_via_proxy(8002, f"pd_s{spec}_c16", 16, num_requests=64)
        row16 = format_row(r16)
        print(f"    -> TPOT_p90={row16['TPOT_p90']}ms TTFT_p90={row16['TTFT_p90']}ms "
              f"thr={row16['thr']}tok/s", flush=True)
        log_lines.append(f"PD spec={spec} c=16 TPOT_p90={row16['TPOT_p90']}ms "
                         f"TTFT_p90={row16['TTFT_p90']}ms thr={row16['thr']}")
        if r16:
            json.dump(r16, open(f"{RESULTS}/pd_spec{spec}_c16.json", "w"), indent=2)

        p_proxy.terminate()
        time.sleep(1)
        p_pd.send_signal(signal.SIGINT)
        time.sleep(3)

    stop_all()

    print("\n" + "=" * 70)
    print("PHASE 2 SUMMARY")
    print("=" * 70)
    for line in log_lines:
        print(f"  {line}")
    print(f"\n  Results: {RESULTS}/")
    print("=" * 70)


if __name__ == "__main__":
    main()