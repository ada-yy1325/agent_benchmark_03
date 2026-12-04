#!/usr/bin/env python3
"""Extract dual standalone sweep results."""
import json, glob, sys

base = "pd_deployment/results/slo_scan/standalone_mtp/4k1k"
files = sorted(glob.glob(base + "/dual_mtp_4k1k_c*_8*.json"))

if not files:
    print("No result files found")
    sys.exit(1)

print(f"{'c':>4s} {'port':>5s} {'TTFT_p90':>9s} {'TPOT_p90':>9s} {'tok/s':>8s} {'SLO':>4s} {'ok':>8s}")
print("-" * 55)

for f in files:
    d = json.load(open(f))
    c = d["concurrency"]
    port = "8001" if "_8001" in f else "8000"
    ts = d.get("timing", {}).get("timestamp", "?")
    tt = d["ttft_ms"]["p90"]
    tp = d["tpot_ms"]["p90"]
    tks = d["output_tokens_per_s"]
    ok = f"{d['successful_requests']}/{d['planned_requests']}"
    slo = "OK" if tt < 5000 and tp < 30 else "NG"
    print(f"{c:>4d} {port:>5s} {tt:>7.0f}ms {tp:>7.1f}ms {tks:>8.1f} {slo:>4s} {ok:>8s}")

# Summary: combined throughput per c
print(f"\n{'='*55}")
print(f"{'c':>4s} {'combined_tok/s':>15s}")
print(f"{'-'*25}")
total = {}
for f in files:
    d = json.load(open(f))
    c = d["concurrency"]
    total[c] = total.get(c, 0) + d["output_tokens_per_s"]
for c in sorted(total):
    print(f"{c:>4d} {total[c]:>15.1f}")