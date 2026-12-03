#!/usr/bin/env python3
"""PD deployment launcher: starts decode + prefill with vllm patch.

This script applies the Ascend NPU compilation patches, then launches
PD decode and prefill instances directly (without tmux nesting).
Designed to be run via `tmux` long-running session.
"""
import os, sys, subprocess, json, time, glob

# ── 1. Apply compilation patches ──────────────────────────────────────────
def apply_patch():
    patched = False
    be_file = "/opt/mamba/lib/python3.13/site-packages/vllm/compilation/piecewise_backend.py"
    be_bak = be_file + ".bak"
    if not os.path.exists(be_bak):
        os.system(f"cp {be_file} {be_bak}")
        print("[patch] Backup: piecewise_backend.py.bak", flush=True)
    with open(be_file) as f:
        be = f.read()
    if 'bundled_autograd_cache", True)' in be:
        be = be.replace(
            'torch._functorch.config.patch("bundled_autograd_cache", True)',
            'torch._functorch.config.patch("bundled_autograd_cache", False)',
        )
        with open(be_file, "w") as f:
            f.write(be)
        patched = True
        print("[patch] piecewise_backend.py: True→False", flush=True)
    for pyc in glob.glob("/opt/mamba/lib/python3.13/site-packages/vllm/compilation/__pycache__/piecewise_backend*.pyc"):
        os.remove(pyc); print(f"[patch] Deleted pyc: {pyc}", flush=True)
    ac_file = "/opt/mamba/lib/python3.13/site-packages/torch/_functorch/_aot_autograd/autograd_cache.py"
    ac_bak = ac_file + ".bak"
    if not os.path.exists(ac_bak):
        os.system(f"cp {ac_file} {ac_bak}")
        print("[patch] Backup: autograd_cache.py.bak", flush=True)
    with open(ac_file) as f:
        ac = f.read()
    old = 'def should_bundle_autograd_cache() -> bool:\n    return config.bundled_autograd_cache or torch._dynamo.config.caching_precompile'
    new = 'def should_bundle_autograd_cache() -> bool:\n    # Patched for Ascend NPU\n    return False'
    if old in ac:
        ac = ac.replace(old, new)
        with open(ac_file, "w") as f:
            f.write(ac)
        patched = True
        print("[patch] autograd_cache.py: should_bundle→False", flush=True)
    for pyc in glob.glob("/opt/mamba/lib/python3.13/site-packages/torch/_functorch/_aot_autograd/__pycache__/autograd_cache*.pyc"):
        os.remove(pyc); print(f"[patch] Deleted pyc: {pyc}", flush=True)
    if patched:
        print("[patch] ✅ Applied", flush=True)
# ── End patch ──
# ── 2. Config constants ───────────────────────────────────────────────────
PROJECT = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test"
MODEL = f"{PROJECT}/models/DeepSeek-V4-Flash-w8a8-npu16"
TMP = "/tmp/pd_test"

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

def make_additional_config(flashcomm: str) -> str:
    """Generate additional-config JSON. DSA CP requires SP (FlashComm1)."""
    return json.dumps({
        "ascend_compilation_config": {
            "enable_npugraph_ex": False, "enable_static_kernel": False,
        },
        "enable_cpu_binding": True,
        "enable_dsa_cp": (flashcomm == "1"),
        "multistream_overlap_shared_expert": True,
    }, separators=(",", ":"))

KV_EXTRA = {
    "mooncake_protocol": "ascend",
    "prefill": {"dp_size": 1, "tp_size": 8},
    "decode":  {"dp_size": 1, "tp_size": 8},
}

PD_PROFILES = {
    "baseline": {
        "prefill": {"max_num_seqs": 64, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.9, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 128},
        "decode":  {"max_num_seqs": 64, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.9, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 128},
    },
    "opt_v1": {
        "prefill": {"max_num_seqs": 16, "max_num_batched_tokens": 8192, "gpu_memory_utilization": 0.9, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 128},
        "decode":  {"max_num_seqs": 64, "max_num_batched_tokens": 8192, "gpu_memory_utilization": 0.9, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 128},
    },
    # ── opt_v2: Larger block size (256) to reduce KV transfer fragmentation ──
    # Higher block_size = fewer blocks per sequence, less Mooncake transfer overhead
    "opt_v2": {
        "prefill": {"max_num_seqs": 64, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.9, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 256},
        "decode":  {"max_num_seqs": 64, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.92, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 256},
    },
    # ── opt_v3: Reference block size 640 + D memory 0.92 ──
    "opt_v3": {
        "prefill": {"max_num_seqs": 64, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.9, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 640},
        "decode":  {"max_num_seqs": 64, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.92, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 640},
    },
    # ── opt_v4: FlashComm1 asymmetry (P on, D off for more KV memory) ──
    # Reference uses SP=ON on P but OFF on D to save KV cache memory
    "opt_v4": {
        "prefill": {"max_num_seqs": 64, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.9, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 128, "flashcomm": "1"},
        "decode":  {"max_num_seqs": 64, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.92, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 128, "flashcomm": "0"},
    },
# ── S1: num_speculative_tokens=3 (1→3 expect 1.92× decode throughput) ──
    # Theory: 1→3 draft tokens cuts decode steps by ~half, TPOT from 29→15-18ms
    "opt_spec3": {
        "prefill": {"max_num_seqs": 64, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.9, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 128, "num_spec_tokens": 3, "spec_enforce_eager": True},
        "decode":  {"max_num_seqs": 64, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.92, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 128, "num_spec_tokens": 3, "spec_enforce_eager": True},
    },
    "opt_spec3_piecewise": {
        "prefill": {"max_num_seqs": 64, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.9, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 128, "num_spec_tokens": 3, "spec_enforce_eager": False},
        "decode":  {"max_num_seqs": 64, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.92, "cudagraph_mode": "FULL_DECODE_ONLY", "block_size": 128, "num_spec_tokens": 3, "spec_enforce_eager": False},
    },
}
PD_PROFILE = PD_PROFILES["baseline"]  # default, overridden by --profile

def build_args(prefill: bool, port: int) -> list:
    role = "kv_producer" if prefill else "kv_consumer"
    rank = 0 if prefill else 1
    p = PD_PROFILE["prefill" if prefill else "decode"]
    kv_port = 20001 if prefill else 20002
    kv_config = json.dumps({
        "kv_connector": "MooncakeConnector",
        "kv_buffer_device": "npu",
        "kv_role": role, "kv_parallel_size": 1,
        "kv_port": str(kv_port), "kv_rank": rank,
        "kv_buffer_size": 8_000_000_000.0,
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": KV_EXTRA,
    }, separators=(",", ":"))
    args = [
        MODEL, "--host", "0.0.0.0", "--port", str(port),
        "--max-model-len", "133120",
        "--max-num-batched-tokens", str(p["max_num_batched_tokens"]),
        "--served-model-name", "dsv4",
        "--gpu-memory-utilization", str(p["gpu_memory_utilization"]),
        "--max-num-seqs", str(p["max_num_seqs"]),
        "--tensor-parallel-size", "8",
        "--data-parallel-size", "1",
        "--data-parallel-address", "localhost",
        "--data-parallel-rpc-port", "9100",
        "--enable-expert-parallel",
        "--quantization", "ascend",
        "--block-size", str(p.get("block_size", 128)),
        "--speculative-config",
        json.dumps({"method": "mtp", "num_speculative_tokens": p.get("num_spec_tokens", 1), "enforce_eager": p.get("spec_enforce_eager", True)}, separators=(",", ":")),
        "--compilation-config",
        json.dumps({"cudagraph_mode": p["cudagraph_mode"]}, separators=(",", ":")),
        "--kv-transfer-config", kv_config,
        "--additional-config", make_additional_config(p.get("flashcomm", "1")),
        "--tokenizer-mode", "deepseek_v4",
        "--tool-call-parser", "deepseek_v4",
        "--enable-auto-tool-choice",
        "--reasoning-parser", "deepseek_v4",
    ]
    return args
def launch_vllm(name, devices, port, prefill, logfile):
    """Launch vllm instance directly. Returns Popen."""
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = devices
    env["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
    env["HCCL_BUFFSIZE"] = "1024"
    env["TASK_QUEUE_ENABLE"] = "1"
    env["HCCL_OP_EXPANSION_MODE"] = "AIV"
    p = PD_PROFILE["prefill" if prefill else "decode"]
    env["VLLM_ASCEND_ENABLE_FLASHCOMM1"] = p.get("flashcomm", "1")
    env["OMP_NUM_THREADS"] = "10"
    env["OMP_PROC_BIND"] = "false"
    env["HCCL_INTRA_ROCE_ENABLE"] = "1"
    env["ASCEND_BUFFER_POOL"] = "4:8"
    env["LD_LIBRARY_PATH"] = env.get("LD_LIBRARY_PATH", "") + ":/opt/mamba/lib/python3.13/site-packages/mooncake"
    for k, v in MC_ENV.items():
        env[k] = v
    args = build_args(prefill, port)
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
    parser = ap.ArgumentParser(description="PD Direct Launcher")
    parser.add_argument("--profile", default="baseline", choices=list(PD_PROFILES.keys()),
                        help="PD optimization profile")
    args_p = parser.parse_args()
    PD_PROFILE.update(PD_PROFILES[args_p.profile])
    
    os.makedirs(TMP, exist_ok=True)
    apply_patch()
    print("\n" + "="*60, flush=True)
    print(f"PD {args_p.profile} with MTP - Direct launch", flush=True)
    print("="*60, flush=True)
    for f in glob.glob(f"{TMP}/decode*direct.log") + glob.glob(f"{TMP}/prefill*direct.log"):
        try: os.remove(f)
        except: pass
    decode_log = f"{TMP}/decode_direct.log"
    prefill_log = f"{TMP}/prefill_direct.log"
    print("\n[1/4] Starting Decode (NPU 8-15)...", flush=True)
    p_decode = launch_vllm("decode", "8,9,10,11,12,13,14,15", 8001, False, decode_log)
    print("\n[2/4] Waiting for Decode health (up to 30 min)...", flush=True)
    if not wait_health(8001, timeout=1800):
        print("[ERROR] Decode failed!", flush=True)
        p_decode.terminate()
        sys.exit(1)
    print("\n[3/4] Starting Prefill (NPU 0-7)...", flush=True)
    p_prefill = launch_vllm("prefill", "0,1,2,3,4,5,6,7", 8000, True, prefill_log)
    print("\n[4/4] Waiting for Prefill health (up to 30 min)...", flush=True)
    if not wait_health(8000, timeout=1800):
        print("[ERROR] Prefill failed!", flush=True)
        p_decode.terminate()
        p_prefill.terminate()
        sys.exit(1)
    print("\n" + "="*60, flush=True)
    print("PD opt_v1 with MTP: BOTH HEALTHY!", flush=True)
    print("   Prefill: http://127.0.0.1:8000 (NPU 0-7)", flush=True)
    print("   Decode:  http://127.0.0.1:8001 (NPU 8-15)", flush=True)
    print("="*60, flush=True)
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        print("\n[launcher] Shutting down...", flush=True)
        p_decode.terminate()
        p_prefill.terminate()