#!/usr/bin/env python3
"""Standalone (non-PD) single/dual MTP deployment for new-stack re-baseline.

Usage:
  python3 perf_opt/scripts/launch_standalone_mtp.py --mode single          # spec=1 (default)
  python3 perf_opt/scripts/launch_standalone_mtp.py --mode dual            # spec=1
  python3 perf_opt/scripts/launch_standalone_mtp.py --mode dual --spec 2   # spec=2

The command args mirror PD decode minus kv_transfer_config/mooncake.
"""

import os, sys, time, json, subprocess, glob, signal, shutil

PROJECT = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test"
MODEL = f"{PROJECT}/models/DeepSeek-V4-Flash-w8a8-npu16"
TMP = "/tmp/standalone_mtp"

# ── Compilation patch (same as PD launcher) ──
def apply_patch():
    patch = os.path.join(PROJECT, "perf_opt", "patches", "ascend_flash_lowlatency.patch")
    npu_dir = "/opt/mamba/lib/python3.13/site-packages/vllm_ascend"
    if os.path.exists(patch):
        cmd = f"cd {npu_dir} && patch -p1 --forward --force < {patch} 2>/dev/null"
        subprocess.run(cmd, shell=True)
        print(f"[patch] Applied {os.path.basename(patch)}")

def make_additional_config() -> str:
    """Same as PD's decode, DSA CP requires SP."""
    return json.dumps({
        "ascend_compilation_config": {
            "enable_npugraph_ex": False,
            "enable_static_kernel": False,
        },
        "enable_cpu_binding": True,
        "enable_dsa_cp": True,
        "multistream_overlap_shared_expert": True,
    }, separators=(",", ":"))

def build_args(port: int, spec_tokens: int = 1, use_eager: bool = True) -> list:
    """Build vllm serve args for standalone MTP."""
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
        "--tensor-parallel-size", "8",
        "--data-parallel-size", "1",
        "--data-parallel-address", "localhost",
        "--data-parallel-rpc-port", "9100",
        "--enable-expert-parallel",
        "--quantization", "ascend",
        "--block-size", "128",
        "--speculative-config",
        json.dumps(spec_cfg, separators=(",", ":")),
        "--compilation-config",
        json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"}, separators=(",", ":")),
        "--additional-config", make_additional_config(),
        "--tokenizer-mode", "deepseek_v4",
        "--tool-call-parser", "deepseek_v4",
        "--enable-auto-tool-choice",
        "--reasoning-parser", "deepseek_v4",
    ]
    return args

def launch_vllm(name: str, devices: str, port: int, logfile: str, spec_tokens: int = 1, use_eager: bool = True) -> subprocess.Popen:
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
    args = build_args(port, spec_tokens, use_eager)
    cmd = ["vllm", "serve"] + args
    print(f"\n[{name}] Starting vllm devices={devices} port={port}", flush=True)
    with open(logfile, "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    print(f"[{name}] PID={p.pid}", flush=True)
    return p

def wait_health(port, timeout=1800):
    import urllib.request, urllib.error
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            resp = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
            if resp.status == 200:
                print(f"[launcher] :{port} HEALTHY √", flush=True)
                return True
        except (urllib.error.URLError, OSError):
            pass
        remaining = max(0, int(deadline - time.time()))
        if remaining % 60 < 10:
            print(f"[launcher] :{port} ... {remaining}s", flush=True)
        time.sleep(10)
    return False

if __name__ == "__main__":
    import argparse as ap
    parser = ap.ArgumentParser(description="Standalone MTP Launcher")
    parser.add_argument("--mode", default="dual", choices=["single", "dual"],
                        help="single=1×TP8(NPU0-7), dual=2×TP8(NPU0-7+NPU8-15)")
    parser.add_argument("--spec", type=int, default=1, choices=[1, 2, 3],
                        help="num_speculative_tokens for MTP (default: 1)")
    parser.add_argument("--no-eager", action="store_true",
                        help="Disable enforce_eager in speculative config (enable graph/cudagraph mode)")
    args_p = parser.parse_args()
    spec = args_p.spec
    use_eager = not args_p.no_eager

    os.makedirs(TMP, exist_ok=True)
    apply_patch()

    eager_str = "eager" if use_eager else "graph"
    print("\n" + "="*60, flush=True)
    print(f"Standalone {args_p.mode}_mtp spec={spec} {eager_str} Deployment", flush=True)
    print("="*60, flush=True)

    procs = []
    if args_p.mode in ("single", "dual"):
        log0 = f"{TMP}/server0.log"
        print(f"\n{'[1/1]' if args_p.mode=='single' else '[1/2]'} Starting Server 0 (NPU 0-7)...", flush=True)
        p0 = launch_vllm("server0", "0,1,2,3,4,5,6,7", 8000, log0, spec, use_eager)
        procs.append(p0)
        print(f"\nWaiting for :8000 health...", flush=True)
        if not wait_health(8000):
            print("[ERROR] Server 0 failed!", flush=True)
            for p in procs: p.terminate()
            sys.exit(1)

    if args_p.mode == "dual":
        log1 = f"{TMP}/server1.log"
        print(f"\n[2/2] Starting Server 1 (NPU 8-15)...", flush=True)
        p1 = launch_vllm("server1", "8,9,10,11,12,13,14,15", 8001, log1, spec, use_eager)
        procs.append(p1)
        print(f"\nWaiting for :8001 health...", flush=True)
        if not wait_health(8001):
            print("[ERROR] Server 1 failed!", flush=True)
            for p in procs: p.terminate()
            sys.exit(1)

    print("\n" + "="*60, flush=True)
    print(f"{args_p.mode}_mtp spec={spec} {eager_str}: ALL HEALTHY!", flush=True)
    for i, p in enumerate(procs):
        print(f"   Server {i}: http://127.0.0.1:{8000+i} (PID={p.pid})", flush=True)
    print("="*60, flush=True)
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        print("\n[launcher] Shutting down...", flush=True)
        for p in procs:
            p.terminate()