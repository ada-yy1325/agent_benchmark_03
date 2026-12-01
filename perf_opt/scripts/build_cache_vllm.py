#!/usr/bin/env python3
"""Patch torch autograd cache to avoid 'expected OutputCode' AssertionError.
Then build the compilation cache by running vllm serve with piecewise cudagraph.
"""
import sys, os

# ── Patch BEFORE any vllm imports ──
import torch._functorch.config as _functorch_cfg
_functorch_cfg.bundled_autograd_cache = False
print("[patch] bundled_autograd_cache = False", flush=True)

# Also patch unwrap_output_code to be lenient
import torch._functorch._aot_autograd.autograd_cache as _ac
_orig_should_bundle = _ac.should_bundle_autograd_cache

def _patched_should_bundle() -> bool:
    result = _orig_should_bundle()
    if result:
        print("[patch] should_bundle_autograd_cache would be True, forcing False", flush=True)
    return False

_ac.should_bundle_autograd_cache = _patched_should_bundle
print("[patch] should_bundle_autograd_cache patched", flush=True)

# Now import the rest
import subprocess, json, time

os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
os.environ["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HCCL_BUFFSIZE"] = "1024"
os.environ["TASK_QUEUE_ENABLE"] = "1"
os.environ["HCCL_OP_EXPANSION_MODE"] = "AIV"
os.environ["VLLM_ASCEND_ENABLE_FLASHCOMM1"] = "1"
os.environ["OMP_NUM_THREADS"] = "10"
os.environ["HCCL_INTRA_ROCE_ENABLE"] = "1"
os.environ["ASCEND_BUFFER_POOL"] = "4:8"

MODEL = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test/models/DeepSeek-V4-Flash-w8a8-npu16"

# Use FULL_DECODE_ONLY cudagraph (which triggers piecewise backend)
# but with the patch applied, it should work
cc = json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"})
additional = json.dumps({
    "ascend_compilation_config": {
        "enable_npugraph_ex": False,
        "enable_static_kernel": False
    },
    "enable_cpu_binding": True,
    "enable_dsa_cp": True,
    "multistream_overlap_shared_expert": True
})

cmd = [
    "vllm", "serve", MODEL,
    "--host", "0.0.0.0", "--port", "9000",
    "--max-model-len", "133120",
    "--max-num-batched-tokens", "8192",
    "--max-num-seqs", "64",
    "--tensor-parallel-size", "8",
    "--enable-expert-parallel",
    "--quantization", "ascend",
    "--block-size", "128",
    "--gpu-memory-utilization", "0.9",
    "--compilation-config", cc,
    "--additional-config", additional,
]

print(f"[build] Starting vllm serve with FULL_DECODE_ONLY cudagraph...", flush=True)
print(f"[build] compilation-config: {cc}", flush=True)

p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     text=True, bufsize=1)
start = time.time()
line_count = 0
try:
    for line in p.stdout:
        line_count += 1
        print(line, end="", flush=True)
        if "Uvicorn running" in line or "Application startup complete" in line:
            elapsed = time.time() - start
            print(f"\n[build] SUCCESS! Server started in {elapsed:.0f}s", flush=True)
            time.sleep(10)
            break
        if time.time() - start > 600:
            print(f"\n[build] TIMEOUT after 600s", flush=True)
            break
finally:
    rc = p.poll()
    if rc is None:
        p.terminate()
        p.wait()
    elapsed = time.time() - start
    print(f"\n[build] Done: {elapsed:.0f}s, {line_count} lines, rc={p.returncode}", flush=True)
    cache_dir = "/root/.cache/vllm/torch_compile_cache/"
    if os.path.isdir(cache_dir):
        for entry in sorted(os.listdir(cache_dir)):
            full = os.path.join(cache_dir, entry)
            if os.path.isdir(full):
                fcount = sum(1 for _ in os.walk(full) for __ in _[2])
                print(f"[build] Cache hash {entry}: {fcount} files", flush=True)
            else:
                print(f"[build] Cache entry: {entry}", flush=True)