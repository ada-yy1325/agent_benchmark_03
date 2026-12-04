#!/usr/bin/env python3
"""Sweep dual standalone MTP: run two parallel benchmarks per concurrency level."""

import subprocess
import sys
import os
from datetime import datetime

BENCH = "perf_opt/scripts/bench_serving.py"
MODEL = "models/DeepSeek-V4-Flash-w8a8-npu16"
OUTDIR = "pd_deployment/results/slo_scan/standalone_mtp/4k1k"
STATSDIR = "perf_opt/npu_stats"

CONCURRENCIES = [1, 2, 4, 8, 16, 32, 48]
# Already have c=48 results, but rerun for consistency

def run_bench(port, c, nr):
    """Run bench_serving.py, return subprocess.Popen."""
    case = f"dual_mtp_4k1k_c{c}_{port}"
    out = f"{OUTDIR}/{case}.json"
    stats = f"{STATSDIR}/{case}_npu.csv"
    cmd = [
        sys.executable, BENCH,
        "--base-url", f"http://127.0.0.1:{port}/v1",
        "--served-name", "dsv4",
        "--model-dir", MODEL,
        "--input-len", "4096",
        "--output-len", "1024",
        "--concurrency", str(c),
        "--num-requests", str(nr),
        "--case-id", case,
        "--out", out,
        "--npu-stats", stats,
    ]
    logfile = f"/tmp/s_{port}_c{c}.log"
    with open(logfile, "w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    return proc, logfile

def read_last_line(path):
    try:
        with open(path) as f:
            lines = f.readlines()
            return lines[-1].strip() if lines else "(empty)"
    except Exception as e:
        return f"(error: {e})"


os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(STATSDIR, exist_ok=True)

print(f"=== Dual standalone MTP spec=1 4k1k sweep === {datetime.now()}")

for c in CONCURRENCIES:
    nr = max(c * 4, 16)  # 4 epochs at min
    t0 = datetime.now()
    print(f"\n[{t0.strftime('%H:%M:%S')}] c={c} x2, nr={nr}")

    p0, log0 = run_bench(8000, c, nr)
    p1, log1 = run_bench(8001, c, nr)

    p0.wait()
    p1.wait()
    rc0, rc1 = p0.returncode, p1.returncode
    elapsed = (datetime.now() - t0).total_seconds()

    line0 = read_last_line(log0)
    line1 = read_last_line(log1)
    print(f"  8000: rc={rc0}  {line0}")
    print(f"  8001: rc={rc1}  {line1}")
    print(f"  elapsed: {elapsed:.0f}s")

    if rc0 != 0 or rc1 != 0:
        print(f"  [WARN] non-zero exit codes, continuing...")

print(f"\n=== ALL DONE === {datetime.now()}")