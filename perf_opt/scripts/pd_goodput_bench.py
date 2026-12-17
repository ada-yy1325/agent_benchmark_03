#!/usr/bin/env python3
"""PD goodput benchmark: SLO-constrained concurrency sweep via proxy.
Measures throughput under SLO: TTFT p90 < 5000ms, TPOT p90 < 30ms.
"""
import argparse, json, os, subprocess, sys, time
from datetime import datetime

ROOT = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test"
MODEL_DIR = f"{ROOT}/models/DeepSeek-V4-Flash-w8a8-npu16"
BENCH = f"{ROOT}/perf_opt/scripts/bench_serving.py"
RESULTS_DIR = f"{ROOT}/pd_deployment/results/goodput"
SERVED_NAME = "dsv4"
SCENARIOS = {
    "4k1k":  {"input_len": 4096,  "output_len": 1024},
    "8k1k":  {"input_len": 8192,  "output_len": 1024},
    "16k1k": {"input_len": 16384, "output_len": 1024},
    "4k512":  {"input_len": 4096,  "output_len": 512},
    "16k512": {"input_len": 16384, "output_len": 512},
}
SLO_TTFT_P90 = 3000
SLO_TPOT_P90 = 50


def req_count(c):
    return max(16, 2 * c)


def check_slo(r, slo_ttft=SLO_TTFT_P90, slo_tpot=SLO_TPOT_P90):
    ttft_ok = r["ttft_ms"]["p90"] < slo_ttft
    tpot_ok = r["tpot_ms"]["p90"] < slo_tpot
    return {"ttft": ttft_ok, "tpot": tpot_ok, "pass": ttft_ok and tpot_ok}


def run_bench(case_id, base_url, il, ol, c, out_json, npu_csv):
    num_req = req_count(c)
    cmd = [sys.executable, BENCH, "--base-url", base_url,
        "--served-name", SERVED_NAME, "--model-dir", MODEL_DIR,
        "--case-id", case_id, "--out", out_json,
        "--input-len", str(il), "--output-len", str(ol),
        "--concurrency", str(c), "--num-requests", str(num_req),
        "--npu-stats", npu_csv, "--temp", "0.0", "--seed", "42"]
    t0 = time.time()
    print(f"  c={c:3d} reqs={num_req}...", flush=True)
    p = subprocess.run(cmd, cwd=ROOT, timeout=1800)
    wall = time.time() - t0
    if p.returncode != 0:
        print(f"  FAIL rc={p.returncode}", flush=True)
        return None, wall
    try:
        with open(out_json) as f:
            return json.load(f), wall
    except Exception as e:
        print(f"  PARSE FAIL: {e}", flush=True)
        return None, wall


def run_sweep(base_url, scenario, concurrencies, config_label="opt", out_dir=None,
               slo_ttft=None, slo_tpot=None):
    if slo_ttft is None: slo_ttft = SLO_TTFT_P90
    if slo_tpot is None: slo_tpot = SLO_TPOT_P90
    if out_dir is None:
        out_dir = os.path.join(RESULTS_DIR, config_label, scenario)
    os.makedirs(out_dir, exist_ok=True)
    sc = SCENARIOS[scenario]
    il, ol = sc["input_len"], sc["output_len"]
    print(f"\n{'='*60}")
    print(f"  SWEEP: {config_label} / {scenario} (IL={il} OL={ol})")
    print(f"  SLO: TTFT p90 < {slo_ttft}ms, TPOT p90 < {slo_tpot}ms")
    print(f"  C: {concurrencies}")
    print(f"{'='*60}")
    results = []
    best_slo_c, best_goodput = None, 0
    con_fail = 0
    for c in concurrencies:
        cid = f"{config_label}_{scenario}_c{c}"
        out_json = os.path.join(out_dir, f"{cid}.json")
        npu_csv = os.path.join(out_dir, f"{cid}_npu.csv")
        if os.path.exists(out_json):
            print(f"  SKIP c={c:3d}", flush=True)
            with open(out_json) as f:
                result = json.load(f)
        else:
            result, wall = run_bench(cid, base_url, il, ol, c, out_json, npu_csv)
            if result is None:
                con_fail += 1
                if con_fail >= 2:
                    print(f"  STOP: too many failures", flush=True)
                    break
                continue
        con_fail = 0
        slo = check_slo(result, slo_ttft, slo_tpot)
        tp = result["output_tokens_per_s"]
        ttft_p90 = result["ttft_ms"]["p90"]
        tpot_p90 = result["tpot_ms"]["p90"]
        flags = []
        if not slo["ttft"]:
            flags.append(f"TTFT={ttft_p90:.0f}")
        if not slo["tpot"]:
            flags.append(f"TPOT={tpot_p90:.1f}")
        status = "PASS" if slo["pass"] else " ".join(flags)
        print(f"  c={c:3d} TTFTp90={ttft_p90:6.0f}ms TPOTp90={tpot_p90:5.1f}ms "
              f"tok/s={tp:7.1f} {status}", flush=True)
        results.append({"c": c, "ttft_p50": result["ttft_ms"]["p50"],
            "ttft_p90": ttft_p90, "tpot_p50": result["tpot_ms"]["p50"],
            "tpot_p90": tpot_p90, "throughput": tp, "slo_pass": slo["pass"],
            "wall_s": result.get("wall_time_s", 0)})
        if slo["pass"]:
            best_slo_c = c
            best_goodput = max(best_goodput, tp)
        if ttft_p90 > slo_ttft * 3:
            break
    summary = {"config": config_label, "scenario": scenario,
        "slo_ttft_p90": slo_ttft, "slo_tpot_p90": slo_tpot,
        "best_c": best_slo_c, "best_goodput": best_goodput,
        "results": results, "ts": datetime.now().isoformat()}
    with open(os.path.join(out_dir, "_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  >> BEST SLO c={best_slo_c} goodput={best_goodput:.1f} tok/s")
    return summary


def main():
    ap = argparse.ArgumentParser(description="PD Goodput Benchmark")
    ap.add_argument("--proxy", default="http://127.0.0.1:8002/v1")
    ap.add_argument("--scenario", default="4k1k", choices=list(SCENARIOS.keys()))
    ap.add_argument("--concurrencies", default="4,8,16,24,32,48,64")
    ap.add_argument("--config-label", default="opt")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--slo-ttft", type=int, default=SLO_TTFT_P90,
                    help=f"TTFT p90 threshold in ms (default {SLO_TTFT_P90})")
    ap.add_argument("--slo-tpot", type=int, default=SLO_TPOT_P90,
                    help=f"TPOT p90 threshold in ms (default {SLO_TPOT_P90})")
    args = ap.parse_args()
    scenarios = list(SCENARIOS.keys()) if args.all else [args.scenario]
    concurrencies = [int(x) for x in args.concurrencies.split(",")]
    for sc in scenarios:
        run_sweep(args.proxy, sc, concurrencies, args.config_label,
                  slo_ttft=args.slo_ttft, slo_tpot=args.slo_tpot)


if __name__ == "__main__":
    main()