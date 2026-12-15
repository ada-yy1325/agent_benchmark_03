#!/usr/bin/env python3
"""PD+MTP baseline re-measure: deploy P+D(TP8), run c=8/c=16, report goodput.

Usage (on remote):
    python3 perf_opt/scripts/baseline_pd_mtp.py [--spec 1|2|3]
"""

import argparse as ap
import json, os, sys, time, subprocess, signal, urllib.request, urllib.error
from datetime import datetime

PROJECT = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test"
MODEL = PROJECT + "/models/DeepSeek-V4-Flash-w8a8-npu16"
BENCH_SCRIPT = PROJECT + "/perf_opt/scripts/bench_serving.py"
TMP = PROJECT + "/pd_deployment/results/baseline_rescan/logs"
OUT_DIR = PROJECT + "/pd_deployment/results/baseline_rescan"

MC_ENV = {
    "MC_FORCE_TCP": "0", "MC_TCP_PROTO": "tcp", "MC_TCP_BIND_ADDRESS": "127.0.0.1",
    "MC_TCP_LANES_PER_PEER": "1", "MC_TCP_MAX_CONNECTIONS_PER_PEER": "16",
    "MC_TCP_SLICE_SIZE": "1048576", "MC_NUM_TCP_IO_THREADS": "4",
    "MC_SLICE_SIZE": "1048576", "MC_SLICE_TIMEOUT": "30", "MC_RETRY_CNT": "10",
    "MC_HANDSHAKE_CONNECT_TIMEOUT": "300",
    "MC_HANDSHAKE_PORT": "50051", "MC_RPC_PROTOCOL": "tcp",
    "MC_TRANSFER_TIMEOUT": "300", "MC_LOG_LEVEL": "WARNING",
    "MC_ENABLE_PARALLEL_REG_MR": "1",
    "MC_TCP_STATUS_TIMEOUT_SEC": "300",
    "MC_TCP_ADMISSION_TIMEOUT_MS": "30000",
    "MC_TCP_PROGRESS_TIMEOUT_SEC": "30",
}

KV_EXTRA = {
    "mooncake_protocol": "ascend",
    "prefill": {"dp_size": 1, "tp_size": 8},
    "decode":  {"dp_size": 1, "tp_size": 8},
}

ALL_PROCS = []


def make_additional_config():
    return json.dumps({
        "ascend_compilation_config": {"enable_npugraph_ex": False, "enable_static_kernel": False},
        "enable_cpu_binding": True, "enable_dsa_cp": True,
        "multistream_overlap_shared_expert": True,
    }, separators=(",", ":"))


def build_kv_config(role, rank, kv_port):
    return json.dumps({
        "kv_connector": "MooncakeConnector",
        "kv_buffer_device": "npu",
        "kv_role": role,
        "kv_parallel_size": 1,
        "kv_port": str(kv_port),
        "kv_rank": rank,
        "kv_buffer_size": 8_000_000_000.0,
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": KV_EXTRA,
    }, separators=(",", ":"))


def build_args(role, port, tp, kv_rank, kv_port, spec_tokens=1):
    args = [
        MODEL, "--host", "0.0.0.0", "--port", str(port),
        "--max-model-len", "133120",
        "--max-num-batched-tokens", "16384",
        "--served-model-name", "dsv4",
        "--tensor-parallel-size", str(tp),
        "--trust-remote-code",
        "--max-num-seqs", "128",
        "--gpu-memory-utilization", "0.95",
        "--kv-transfer-config", build_kv_config(role, kv_rank, kv_port),
        "--additional-config", make_additional_config(),
        "--no-enable-log-requests",
    ]
    # Only add speculative config for spec > 1 (actual speculative decoding)
    if spec_tokens > 1:
        spec_cfg = {
            "method": "mtp",
            "num_speculative_tokens": spec_tokens,
            "enforce_eager": True,
        }
        args.extend(["--speculative-config", json.dumps(spec_cfg, separators=(",", ":"))])
    return args


def launch(name, devices, port, tp, kv_rank, kv_port, role, log_path, spec):
    cmd = build_args(role, port, tp, kv_rank, kv_port, spec)
    env = {}
    # Only set essential env vars, skip all color/profile vars that break shell
    env["ASCEND_RT_VISIBLE_DEVICES"] = devices
    env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
    env["RAY_DEDUP_LOGS"] = "0"
    env.update(MC_ENV)
    # Also inherit critical system env
    for k in ["PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "HOME", "USER",
              "HCCL_CONNECT_TIMEOUT", "HCCL_EXEC_TIMEOUT",
              "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH",
              "ASCEND_AICPU_PATH", "LD_PRELOAD"]:
        if k in os.environ:
            env[k] = os.environ[k]
    full_cmd = ["python3", "-m", "vllm.entrypoints.openai.api_server"] + cmd
    print(f"[{name}] DEVICES={devices} PORT={port} role={role} spec={spec}", flush=True)
    with open(log_path, "w") as log:
        p = subprocess.Popen(full_cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    print(f"[{name}] PID={p.pid}", flush=True)
    ALL_PROCS.append(p)
    return p


def wait_health(port, timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            resp = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
            if resp.status == 200:
                print(f"[health] :{port} HEALTHY", flush=True)
                return True
        except (urllib.error.URLError, OSError):
            pass
        remaining = max(0, int(deadline - time.time()))
        if remaining % 15 == 5:
            print(f"[health] :{port} ... {remaining}s remaining", flush=True)
        time.sleep(5)
    return False


def run_bench(port, input_len, output_len, concurrency, case_id, out_json):
    num_req = max(16, 2 * concurrency)
    cmd = [
        sys.executable, BENCH_SCRIPT,
        "--base-url", f"http://127.0.0.1:{port}/v1",
        "--served-name", "dsv4",
        "--model-dir", MODEL,
        "--case-id", case_id,
        "--out", out_json,
        "--input-len", str(input_len),
        "--output-len", str(output_len),
        "--concurrency", str(concurrency),
        "--num-requests", str(num_req),
        "--temp", "0", "--seed", "42",
    ]
    print(f"\n[bench] RUN: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, timeout=1800)
    elapsed = time.time() - t0
    print(f"[bench] {case_id} completed in {elapsed:.0f}s, rc={p.returncode}", flush=True)
    if p.returncode != 0:
        return None
    try:
        with open(out_json) as f:
            return json.load(f)
    except Exception as e:
        print(f"[bench] FAIL read {out_json}: {e}", flush=True)
        return None


def shutdown():
    print("\n[shutdown] Killing all processes...", flush=True)
    for pp in ALL_PROCS:
        try:
            pp.terminate()
        except Exception:
            pass
    time.sleep(5)
    for pp in ALL_PROCS:
        try:
            pp.kill()
        except Exception:
            pass
    subprocess.run(
            f"python3 {PROJECT}/perf_opt/scripts/_kill_vllm.py",
            shell=True, capture_output=True)
    print("[shutdown] Done", flush=True)


def check_slo(js):
    tpot90 = js.get("tpot_p90_ms") or js.get("TPOT_p90_ms") or 999
    ttft90 = js.get("ttft_p90_ms") or js.get("TTFT_p90_ms") or 999
    tp = js.get("tokens_per_second") or 0
    ok = ttft90 < 5000 and tpot90 < 30
    return ok, ttft90, tpot90, tp


if __name__ == "__main__":
    parser = ap.ArgumentParser(description="PD+MTP Baseline Re-scan")
    parser.add_argument("--spec", type=int, default=1, choices=[1, 2, 3])
    args = parser.parse_args()
    spec = args.spec

    ts = datetime.now().strftime("%m%d_%H%M")
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    subprocess.run(
        f"python3 {PROJECT}/perf_opt/scripts/_kill_vllm.py",
        shell=True, capture_output=True)
    time.sleep(3)

    print(f"\n{'='*60}")
    print(f"PD+MTP spec={spec} Baseline Rescan -- {ts}")
    print(f"{'='*60}\n")

    print("[STEP 1/4] Starting Prefill (NPU 0-7, port 8000)...", flush=True)
    p_log = f"{TMP}/prefill_0.log"
    launch("prefill_0", "0,1,2,3,4,5,6,7", 8000, 8, 0, 20001, "kv_producer", p_log, spec)
    if not wait_health(8000):
        print("[ERROR] Prefill failed to become healthy!", flush=True)
        print("[ERROR] Last 30 lines of prefill_0.log:", flush=True)
        try:
            tail = subprocess.run(["tail", "-30", p_log], capture_output=True, text=True)
            print(tail.stdout, flush=True)
        except Exception:
            pass
        shutdown()
        sys.exit(1)

    print("\n[STEP 2/4] Starting Decode (NPU 8-15, port 8001)...", flush=True)
    d_log = f"{TMP}/decode_0.log"
    launch("decode_0", "8,9,10,11,12,13,14,15", 8001, 8, 1, 20003, "kv_consumer", d_log, spec)
    if not wait_health(8001):
        print("[ERROR] Decode failed to become healthy!", flush=True)
        print("[ERROR] Last 30 lines of decode_0.log:", flush=True)
        try:
            tail = subprocess.run(["tail", "-30", d_log], capture_output=True, text=True)
            print(tail.stdout, flush=True)
        except Exception:
            pass
        shutdown()
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"PD+MTP spec={spec}: ALL INSTANCES HEALTHY!")
    print(f"  P: http://127.0.0.1:8000 (NPU 0-7)")
    print(f"  D: http://127.0.0.1:8001 (NPU 8-15)")
    print(f"{'='*60}\n")

    results = {}
    for c in [8, 16]:
        case_id = f"pd_mtp_4k1k_c{c}_spec{spec}_rescan_{ts}"
        out_json = f"{OUT_DIR}/{case_id}.json"
        print(f"\n[STEP 3/4] Bench c={c} (4K->1K, N={max(16,2*c)})...", flush=True)

        js = run_bench(8000, 4096, 1024, c, case_id, out_json)
        if js is None:
            print(f"[ERROR] Benchmark c={c} FAILED!", flush=True)
            results[c] = None
            continue

        ok, ttft90, tpot90, tp = check_slo(js)
        results[c] = {
            "ok": ok, "ttft90": ttft90, "tpot90": tpot90,
            "goodput": tp if ok else 0, "raw_tp": tp,
        }
        status = "PASS" if ok else "FAIL"
        print(f"\n  c={c}: SLO {status} | TTFT p90={ttft90:.0f}ms | "
              f"TPOT p90={tpot90:.1f}ms | TP={tp:.1f} tok/s", flush=True)

    print(f"\n{'='*60}")
    print(f"PD+MTP spec={spec} BASELINE RESULTS (4K->1K)")
    print(f"{'='*60}")
    print(f"{'c':>5s}  {'TTFT p90':>10s}  {'TPOT p90':>10s}  "
          f"{'TP tok/s':>10s}  {'SLO':>8s}  {'Goodput':>10s}")
    print("-" * 65)
    goodput_best = 0
    for c in [8, 16]:
        r = results.get(c)
        if r:
            st = "OK" if r["ok"] else "FAIL"
            gp = r["goodput"]
            if gp > goodput_best:
                goodput_best = gp
            print(f"{c:5d}  {r['ttft90']:10.0f}  {r['tpot90']:10.1f}  "
                  f"{r['raw_tp']:10.1f}  {st:>8s}  {gp:10.1f}")
        else:
            print(f"{c:5d}  {'FAIL':>10s}  {'FAIL':>10s}  "
                  f"{'FAIL':>10s}  {'FAIL':>8s}  {'FAIL':>10s}")
    print(f"\n  Best goodput: {goodput_best:.1f} tok/s")
    print(f"  Results: {OUT_DIR}/")
    print(f"{'='*60}")

    shutdown()