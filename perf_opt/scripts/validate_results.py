#!/usr/bin/env python3
"""SLO result self-consistency validator.

Guard rails (from optimization discipline):
  Check 1: throughput ≈ c × 1000 / (TTFT_mean + TPOT_mean × output_len)
           Deviation >10% → flag "data_contradiction"
  Check 2: TPOT p90 monotonically non-decreasing with concurrency
  Check 3: Same-point retest variance <5% on output_tokens_per_s

Usage:
  python3 perf_opt/scripts/validate_results.py <result.json> [--strict]
"""

import json, sys, argparse, os, glob
from collections import defaultdict

def validate_single(r: dict, strict: bool = False) -> list:
    """Validate one result dict, return list of warning strings."""
    warnings = []
    c = r.get("concurrency", 0)
    o = r.get("output_len", 0)
    measured = r.get("output_tokens_per_s", 0)
    ttft_mean = r.get("ttft_ms", {}).get("mean", 0)
    tpot_mean = r.get("tpot_ms", {}).get("mean", 0)
    tpot_p90 = r.get("tpot_ms", {}).get("p90", 0)

    if c > 0 and o > 0 and ttft_mean > 0 and tpot_mean > 0:
        # Check 1: throughput self-consistency
        # Throughput ≈ c * out_len * 1000 / (TTFT_mean + TPOT_mean * out_len)
        # (num_req * out_len) / ((num_req / c) * per_req_time) = c * out_len / per_req_time
        expected_tps = c * o * 1000.0 / (ttft_mean + tpot_mean * o)
        if measured > 0:
            deviation = abs(measured - expected_tps) / measured * 100
            if deviation > 10:
                warnings.append(
                    f"[C1 DATA_CONTRADICTION] c={c}: measured={measured:.1f} tok/s, "
                    f"expected≈{expected_tps:.1f} tok/s (deviation={deviation:.1f}%)")
            elif strict and deviation > 5:
                warnings.append(
                    f"[C1 WARN] c={c}: deviation={deviation:.1f}% (>5% strict threshold)")
    return warnings

def validate_group(results: list, strict: bool = False) -> list:
    """Validate a group of results (same scenario, ordered by concurrency)."""
    warnings = []
    sorted_results = sorted(results, key=lambda r: r.get("concurrency", 0))

    # Check 2: TPOT p90 monotonic (with 0.5ms tolerance for rounding)
    prev_tpot, prev_c = None, None
    for r in sorted_results:
        c = r.get("concurrency", 0)
        tpot = r.get("tpot_ms", {}).get("p90", 0)
        if prev_tpot is not None and tpot < prev_tpot - 0.5:
            warnings.append(
                f"[C2 TPOT_NON_MONOTONIC] c={c}: TPOT p90={tpot:.1f}ms < "
                f"previous c={prev_c} TPOT p90={prev_tpot:.1f}ms")
        prev_tpot, prev_c = tpot, c

    # Check 3: Same-point retest variance
    by_case = defaultdict(list)
    for r in sorted_results:
        by_case[r.get("case_id", "unknown")].append(r)
    for case_id, group in by_case.items():
        if len(group) >= 2:
            tps_values = [g.get("output_tokens_per_s", 0) for g in group]
            if min(tps_values) > 0:
                variance = (max(tps_values) - min(tps_values)) / min(tps_values) * 100
                if variance > 5:
                    warnings.append(
                        f"[C3 RETEST_UNSTABLE] {case_id}: "
                        f"throughput range [{min(tps_values):.1f}, {max(tps_values):.1f}] tok/s, "
                        f"variance={variance:.1f}% (>5%)")
    return warnings

def main():
    parser = argparse.ArgumentParser(description="SLO result validator")
    parser.add_argument("paths", nargs="+", help="JSON result file(s) or glob patterns")
    parser.add_argument("--strict", action="store_true", help="Enable strict mode (5%% threshold for C1)")
    args = parser.parse_args()

    all_results = []
    errors = 0

    for path in args.paths:
        for filepath in glob.glob(path) or [path]:
            if not os.path.isfile(filepath):
                print(f"[SKIP] not a file: {filepath}")
                continue
            try:
                with open(filepath) as f:
                    r = json.load(f)
                all_results.append(r)
                ws = validate_single(r, strict=args.strict)
                if ws:
                    for w in ws:
                        print(w)
                        errors += 1
            except Exception as e:
                print(f"[ERROR] reading {filepath}: {e}")
                errors += 1

    if all_results:
        group_ws = validate_group(all_results, strict=args.strict)
        for w in group_ws:
            print(w)
            errors += 1

    print(f"\n[validate] {len(all_results)} files checked, {errors} warnings/errors")
    sys.exit(0 if errors == 0 else 1)

if __name__ == "__main__":
    main()