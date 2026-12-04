#!/usr/bin/env python3
"""PD with MTP speculative decoding: 1xP(TP8) + 1xD(TP8).

D-side DP (TP4/TP2) proven infeasible on 64GB NPUs due to EP scaling
(EP=2 at TP4 stores 128 experts/card, 60GB/card OOM). TP8 is the
minimum viable TP for this model on Ascend 910B2C.

This launcher improves upon launch_pd_direct.py by adding MTP decoding
(--speculative-config method=mtp) on both P and D.

Usage:
    python3 perf_opt/scripts/launch_pd_dp.py            # spec=1 (default)
    python3 perf_opt/scripts/launch_pd_dp.py --spec 2   # spec=2
    python3 perf_opt/scripts/launch_pd_dp.py --spec 3   # spec=3
"""

import argparse as ap
import os, sys, time, json, subprocess, glob

PROJECT = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test"
MODEL = PROJECT + "/models/DeepSeek-V4-Flash-w8a8-npu16"
TMP = "/tmp/pd_dp"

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

P_INSTANCES = [
    {"name": "prefill_0", "devices": "0,1,2,3,4,5,6,7", "port": 8000,
     "tp": 8, "dl_rank": 0, "kv_rank": 0, "dl_port": 9100},
]

D_INSTANCES = [
    {"name": "decode_0", "devices": "8,9,10,11,12,13,14,15", "port": 8001, "tp": 8, "kv_rank": 1, "dl_rank": 0, "dl_port": 9200},
]

KV_PARALLEL_SIZE = 1

def apply_patch():
    patch = os.path.join(PROJECT, "perf_opt", "patches", "ascend_flash_lowlatency.patch")
    npu_dir = "/opt/mamba/lib/python3.13/site-packages/vllm_ascend"
    if os.path.exists(patch):
        subprocess.run("cd " + npu_dir + " && patch -p1 --forward --force < " + patch + " 2>/dev/null", shell=True)
        print("[patch] Applied " + os.path.basename(patch))

def make_additional_config():
    return json.dumps({
        "ascend_compilation_config": {"enable_npugraph_ex": False, "enable_static_kernel": False},
        "enable_cpu_binding": True, "enable_dsa_cp": True, "multistream_overlap_shared_expert": True,
    }, separators=(",", ":"))

def build_kv_config(role, rank, kv_port):
    return json.dumps({
        "kv_connector": "MooncakeConnector",
        "kv_buffer_device": "npu",
        "kv_role": role,
        "kv_parallel_size": KV_PARALLEL_SIZE,
        "kv_port": str(kv_port),
        "kv_rank": rank,
        "kv_buffer_size": 8_000_000_000.0,
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": KV_EXTRA,
    }, separators=(",", ":"))

def build_args(role, port, tp, dl_rank, dl_port, kv_rank, kv_port, spec_tokens=1, use_eager=True):
    spec_cfg = {"method": "mtp", "num_speculative_tokens": spec_tokens}
    if use_eager:
        spec_cfg["enforce_eager"] = True
    args = [
        MODEL, "--host", "0.0.0.0", "--port", str(port),
        "--max-model-len", "133120",
        "--max-num-batched-tokens", "16384",
        "--served-model-name", "dsv4",
        "--gpu-memory-utilization", "0.9",
        "--max-num-seqs", "64",
        "--tensor-parallel-size", str(tp),
        "--data-parallel-size", "1",
        "--data-parallel-address", "localhost",
        "--data-parallel-rpc-port", str(dl_port),
        "--enable-expert-parallel",
        "--quantization", "ascend",
        "--block-size", "128",
        "--speculative-config",
        json.dumps(spec_cfg, separators=(",", ":")),
        "--compilation-config",
        json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"}, separators=(",", ":")),
        "--kv-transfer-config", build_kv_config(role, kv_rank, kv_port),
        "--additional-config", make_additional_config(),
        "--tokenizer-mode", "deepseek_v4",
        "--tool-call-parser", "deepseek_v4",
        "--enable-auto-tool-choice",
        "--reasoning-parser", "deepseek_v4",
    ]
    return args

def launch_vllm(name, devices, port, tp, dl_rank, dl_port, kv_rank, kv_port, role, logfile, spec_tokens=1, use_eager=True):
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = devices
    env["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
    env["HCCL_BUFFSIZE"] = "1024"
    env["TASK_QUEUE_ENABLE"] = "1"
    env["HCCL_OP_EXPANSION_MODE"] = "AIV"
    env["VLLM_ASCEND_ENABLE_FLASHCOMM1"] = "1"
    env["OMP_NUM_THREADS"] = "10"
    env["OMP_PROC_BIND"] = "false"
    env["HCCL_INTRA_ROCE_ENABLE"] = "1"
    env["ASCEND_BUFFER_POOL"] = "4:8"
    for k, v in MC_ENV.items():
        env[k] = v
    args = build_args(role, port, tp, dl_rank, dl_port, kv_rank, kv_port, spec_tokens, use_eager)
    cmd = ["vllm", "serve"] + args
    print("\n[" + name + "] Starting vllm devices=" + devices + " port=" + str(port) + " tp=" + str(tp), flush=True)
    with open(logfile, "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    print("[" + name + "] PID=" + str(p.pid), flush=True)
    return p

def wait_health(port, timeout=1800):
    import urllib.request, urllib.error
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            resp = urllib.request.urlopen("http://127.0.0.1:" + str(port) + "/health", timeout=5)
            if resp.status == 200:
                print("[launcher] :" + str(port) + " HEALTHY", flush=True)
                return True
        except (urllib.error.URLError, OSError):
            pass
        remaining = max(0, int(deadline - time.time()))
        if remaining % 30 < 10:
            print("[launcher] :" + str(port) + " ... " + str(remaining) + "s", flush=True)
        time.sleep(10)
    return False

if __name__ == "__main__":
    parser = ap.ArgumentParser(description="PD+MTP Launcher")
    parser.add_argument("--spec", type=int, default=1, choices=[1, 2, 3],
                        help="num_speculative_tokens for MTP (default: 1)")
    parser.add_argument("--no-eager", action="store_true",
                        help="Disable enforce_eager in speculative config (enable graph/cudagraph mode)")
    args_p = parser.parse_args()
    spec = args_p.spec
    use_eager = not args_p.no_eager

    os.makedirs(TMP, exist_ok=True)
    apply_patch()
    print("\n" + "=" * 60)
    eager_str = "eager" if use_eager else "graph"
    print(f"PD+MTP: 1xP(TP8) + 1xD(TP8) spec={spec} {eager_str} with speculative decoding")
    print("=" * 60)

    all_procs, all_d_ports = [], []

    # Start P
    p_cfg = P_INSTANCES[0]
    p_log = TMP + "/prefill_0.log"
    print("\n[1/2] Starting Prefill (NPU " + p_cfg["devices"] + ")...")
    p = launch_vllm(p_cfg["name"], p_cfg["devices"], p_cfg["port"],
                     p_cfg["tp"], p_cfg["dl_rank"], p_cfg["dl_port"],
                     p_cfg["kv_rank"], 20001, "kv_producer", p_log, spec, use_eager)
    all_procs.append(p)
    if not wait_health(p_cfg["port"]):
        print("[ERROR] Prefill failed!")
        for pp in all_procs:
            pp.terminate()
        sys.exit(1)

    # Start D instances
    for i, d_cfg in enumerate(D_INSTANCES):
        d_log = TMP + "/decode_" + str(i) + ".log"
        kv_port = 20003 + i
        print("\n[2/2] Starting Decode (NPU " + d_cfg["devices"] + ")...")
        d = launch_vllm(d_cfg["name"], d_cfg["devices"], d_cfg["port"],
                         d_cfg["tp"], d_cfg["dl_rank"], d_cfg["dl_port"],
                         d_cfg["kv_rank"], kv_port, "kv_consumer", d_log, spec, use_eager)
        all_procs.append(d)
        all_d_ports.append(d_cfg["port"])

    print("\n[2/2] Waiting for Decode instance...")
    for port in all_d_ports:
        if not wait_health(port, timeout=1800):
            print("[ERROR] Decode :" + str(port) + " failed!")
            for pp in all_procs:
                pp.terminate()
            sys.exit(1)

    print("\n" + "=" * 60)
    print(f"PD+MTP spec={spec} {eager_str}: ALL 2 INSTANCES HEALTHY!")
    print("   Prefill: http://127.0.0.1:8000 (NPU 0-7, TP8)")
    for i, port in enumerate(all_d_ports):
        print("   Decode " + str(i) + ": http://127.0.0.1:" + str(port) + " (NPU 8-15, TP8)")
    print("=" * 60)
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        print("\n[launcher] Shutting down...")
        for pp in all_procs:
            pp.terminate()