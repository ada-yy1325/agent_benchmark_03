#!/usr/bin/env python3
"""Fix compilation cache issues on Ascend NPU and build the torch compile cache.

Root cause: autograd_cache.unwrap_output_code expects OutputCode wrapping,
but Ascend NPU compilation returns raw GraphModule.

Fix: patch autograd_cache.py to accept GraphModule in unwrap_output_code,
     and piecewise_backend.py to set bundled_autograd_cache=False.
"""
import os, sys, subprocess, json, time, glob

# ── 1. Patch piecewise_backend.py ──
BE_FILE = "/opt/mamba/lib/python3.13/site-packages/vllm/compilation/piecewise_backend.py"
with open(BE_FILE, "r") as f:
    be_orig = f.read()
be_bak = BE_FILE + ".bak"
if not os.path.exists(be_bak):
    os.system(f"cp {BE_FILE} {be_bak}")
    print("[patch] Backup: piecewise_backend.py.bak", flush=True)

be_patched = be_orig.replace(
    'torch._functorch.config.patch("bundled_autograd_cache", True)',
    'torch._functorch.config.patch("bundled_autograd_cache", False)',
)
with open(BE_FILE, "w") as f:
    f.write(be_patched)
print(f"[patch] piecewise_backend.py: True→False done", flush=True)

# Delete .pyc
for pyc in glob.glob("/opt/mamba/lib/python3.13/site-packages/vllm/compilation/__pycache__/piecewise_backend*.pyc"):
    os.remove(pyc)
    print(f"[patch] Deleted .pyc: {pyc}", flush=True)

# ── 2. Patch autograd_cache.py ──
AC_FILE = "/opt/mamba/lib/python3.13/site-packages/torch/_functorch/_aot_autograd/autograd_cache.py"
with open(AC_FILE, "r") as f:
    ac_orig = f.read()
ac_bak = AC_FILE + ".bak"
if not os.path.exists(ac_bak):
    os.system(f"cp {AC_FILE} {ac_bak}")
    print("[patch] Backup: autograd_cache.py.bak", flush=True)

# Replace the unwrap_output_code to accept GraphModule
old_unwrap = """                if not isinstance(obj, OutputCode):
                    raise AssertionError(f"expected OutputCode, got {type(obj)}")"""
new_unwrap = """                from torch.fx import GraphModule as _GM
                if isinstance(obj, _GM):
                    # Ascend NPU returns GraphModule instead of OutputCode-wrap
                    obj = OutputCode(obj, obj.graph, None)
                elif not isinstance(obj, OutputCode):
                    raise AssertionError(f"expected OutputCode, got {type(obj)}")"""

ac_patched = ac_orig.replace(old_unwrap, new_unwrap)
count = ac_orig.count(old_unwrap)
with open(AC_FILE, "w") as f:
    f.write(ac_patched)
print(f"[patch] autograd_cache.py: {count} unwrap_output_code patched", flush=True)

# Delete .pyc
for pyc in glob.glob("/opt/mamba/lib/python3.13/site-packages/torch/_functorch/_aot_autograd/__pycache__/autograd_cache*.pyc"):
    os.remove(pyc)
    print(f"[patch] Deleted .pyc: {pyc}", flush=True)

# ── 3. Environment ──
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

# Full compilation: use default mode (piecewise) with FULL_DECODE_ONLY cudagraph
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

print(f"\n[build] Starting vllm serve with FULL_DECODE_ONLY + patches...", flush=True)
print(f"[build] cc: {cc}", flush=True)
sys.stdout.flush()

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
        if time.time() - start > 900:
            print(f"\n[build] TIMEOUT after 900s", flush=True)
            break
finally:
    rc = p.poll()
    if rc is None:
        p.terminate()
        p.wait()
    elapsed = time.time() - start
    print(f"\n[build] Done: {elapsed:.0f}s, {line_count} lines, rc={p.returncode}", flush=True)

    # Check cache
    cache_dir = "/root/.cache/vllm/torch_compile_cache/"
    if os.path.isdir(cache_dir):
        for entry in sorted(os.listdir(cache_dir)):
            full = os.path.join(cache_dir, entry)
            if os.path.isdir(full):
                fcount = sum(1 for r, d, fs in os.walk(full) for f in fs)
                print(f"[build] Cache hash {entry}: {fcount} files", flush=True)
                if fcount > 0:
                    for r, d, fs in os.walk(full):
                        for f in sorted(fs)[:5]:
                            print(f"[build]   {r}/{f}", flush=True)
                        if len(fs) > 5:
                            print(f"[build]   ... and {len(fs)-5} more", flush=True)
            else:
                print(f"[build] Cache entry: {entry}", flush=True)
    else:
        print("[build] No cache directory found!", flush=True)