#!/usr/bin/env python3
"""
PD Optimization Sweep: test configs and find best SLO-constrained goodput.

Usage (remote):
    python3 perf_opt/scripts/pd_opt_sweep.py        # single config
    python3 perf_opt/scripts/pd_opt_sweep.py --all  # sweep 3 configs
    python3 perf_opt/scripts/pd_opt_sweep.py --check  # health check only
"""

import argparse, json, os, subprocess, sys, time
from datetime import datetime

PROJECT = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test"
GEN_SCRIPT = f"{PROJECT}/perf_opt/scripts/gen_pd_opt.py"
PROXY_SCRIPT = f"{PROJECT}/perf_opt/scripts/pd_proxy.py"
BENCH_SCRIPT = f"{PROJECT}/perf_opt/scripts/pd_goodput_bench.py"
BENCH_BASE = f"{PROJECT}/perf_opt/scripts/bench_serving.py"
MODEL_DIR = f"{PROJECT}/models/DeepSeek-V4-Flash-w8a8-npu16"
RESULTS_DIR = f"{PROJECT}/pd_deployment/results/goodput"


def health(port, timeout=3):
    import urllib.request
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout)
        return r.status == 200
    except Exception:
        return False


def wait_health(port, timeout=1800):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if health(port):
            elapsed = int(time.time() - deadline + timeout)
            print(f"  [: {port}] HEALTHY (took {elapsed}s)")
            return True
        remaining = max(0, int(deadline - time.time()))
        if remaining % 60 < 5:
            print(f"  [: {port}] waiting... {remaining}s left")
        time.sleep(10)
    print(f"  [: {port}] TIMEOUT after {timeout}s")
    return False


def kill_pd():
    subprocess.run("tmux kill-session -t pd_prefill 2>/dev/null", shell=True)
    subprocess.run("tmux kill-session -t pd_decode 2>/dev/null", shell=True)
    subprocess.run("pkill -f pd_proxy 2>/dev/null", shell=True)
    subprocess.run("pkill -f 'VLLM::' 2>/dev/null", shell=True)
    for port in [8000, 8001, 8002]:
        subprocess.run(f"fuser -k {port}/tcp 2>/dev/null", shell=True)
    time.sleep(3)
    print("[kill] PD + proxy cleaned")


def start_pd(max_seqs, batching, spec, gpu_util):
    cmd = [sys.executable, GEN_SCRIPT,
        "--max-seqs", str(max_seqs), "--batching", str(batching),
        "--spec", str(spec), "--gpu-util", str(gpu_util), "--start"]
    subprocess.run(cmd, cwd=PROJECT, check=True)
    print(f"[pd] Started: max_seqs={max_seqs} batch={batching} spec={spec} gpu={gpu_util}")


def start_proxy():
    log = "/tmp/pd_proxy_opt.log"
    p = subprocess.Popen([sys.executable, PROXY_SCRIPT,
        "--prefill-url", "http://127.0.0.1:8000",
        "--decode-url", "http://127.0.0.1:8001", "--port", "8002"],
        stdout=open(log, "w"), stderr=subprocess.STDOUT)
    print(f"[proxy] PID={p.pid}")
    wait_health(8002, timeout=30)
    return p


def run_bench(config_label, scenario="4k1k", concurrencies=None):
    if concurrencies is None:
        concurrencies = [4, 8, 16, 24, 32, 48, 64]
    cstr = ",".join(str(c) for c in concurrencies)
    subprocess.run([sys.executable, BENCH_SCRIPT,
        "--proxy", "http://127.0.0.1:8002/v1",
        "--scenario", scenario, "--concurrencies", cstr,
        "--config-label", config_label], cwd=PROJECT, check=True)
    sp = os.path.join(RESULTS_DIR, config_label, scenario, "_summary.json")
    if os.path.exists(sp):
        with open(sp) as f:
            return json.load(f)
    return None


def warmup(label):
    wcmd = [sys.executable, BENCH_BASE,
        "--base-url", "http://127.0.0.1:8002/v1",
        "--served-name", "dsv4", "--model-dir", MODEL_DIR,
        "--case-id", f"{label}_warmup", "--out", f"/tmp/{label}_warmup.json",
        "--input-len", "4096", "--output-len", "128",
        "--concurrency", "2", "--num-requests", "4",
        "--npu-stats", f"/tmp/{label}_warmup_npu.csv",
        "--temp", "0.0", "--seed", "42"]
    subprocess.run(wcmd, cwd=PROJECT, timeout=300)
def print_summary(results_list):
    print(f"\n{'='*70}")
    print(f"  GOODPUT SUMMARY (SLO: TTFT p90<5s, TPOT p90<30ms)")
    print(f"{'='*70}")
    print(f"  {'CONFIG':<25s} | {'BEST c':>6s} | {'GOODPUT':>8s}")
    print(f"  {'-'*25}-+-{'-'*6}-+-{'-'*8}")
    best_config, best_goodput = None, 0
    for r in results_list:
        if r is None:
            continue
        cfg = r.get("config", "?")
        best_c = str(r.get("best_c") or "-")
        gp = r.get("best_goodput", 0)
        print(f"  {cfg:<25s} | {best_c:>6s} | {gp:>7.1f}")
        if gp > best_goodput:
            best_goodput = gp
            best_config = cfg
    print(f"\n  ✨ BEST: {best_config} goodput={best_goodput:.1f} tok/s")
    print(f"{'='*70}")


def main():
    ap = argparse.ArgumentParser(description="PD Opt Sweep")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scenario", default="4k1k")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if args.check:
        for port in [8000, 8001, 8002]:
            s = "UP" if health(port) else "DOWN"
            print(f"  :{port} {s}")
        return

    if args.all:
        configs = [
            ("baseline", 64, 16384, 1, 0.90),
            ("opt_ms128", 128, 32768, 1, 0.92),
            ("opt_spec2", 128, 32768, 2, 0.92),
        ]
    else:
        configs = [("opt_ms128", 128, 32768, 1, 0.92)]

    results = []
    for label, ms, bt, sp, gu in configs:
        print(f"\n{'#'*60}\n# CONFIG: {label} ms={ms} bt={bt} sp={sp} gu={gu}\n{'#'*60}")
        kill_pd()
        start_pd(ms, bt, sp, gu)
        if not wait_health(8000, 1800) or not wait_health(8001, 1200):
            print(f"  FAIL: startup timeout for {label}")
            continue
        pp = start_proxy()
        warmup(label)
        time.sleep(2)
        cc = [4,8,16,24,32,48,64] if not args.quick else [8,16,24,32]
        summary = run_bench(label, args.scenario, cc)
        results.append(summary)
        pp.terminate()
        pp.wait(timeout=10)

    print_summary(results)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "_comparison.json"), "w") as f:
        json.dump({"ts": datetime.now().isoformat(),
                   "scenario": args.scenario,
                   "results": results}, f, indent=2)


if __name__ == "__main__":
    main()