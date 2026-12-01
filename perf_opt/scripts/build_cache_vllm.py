#!/usr/bin/env python3
"""Build vLLM torch compile cache with mode=1, cudagraph_mode=NONE.
This avoids the piecewise backend AssertionError on Ascend.
"""
import subprocess, sys, json, os, time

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

cc = json.dumps({"mode": 1, "cudagraph_mode": "NONE"})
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

print(f"Building compile cache with mode=1, cudagraph=NONE...", flush=True)
print(f"compilation-config: {cc}", flush=True)
print(f"additional-config: {additional}", flush=True)
print(f"Command: vllm serve {' '.join(cmd[2:8])}...", flush=True)

p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     text=True, bufsize=1)
start = time.time()
line_count = 0
try:
    for line in p.stdout:
        line_count += 1
        elapsed = time.time() - start
        # Print every line for debugging
        print(line, end="", flush=True)
        if "Uvicorn running" in line or "Application startup complete" in line:
            print(f"\n[BUILD] SUCCESS: Server started in {elapsed:.0f}s, {line_count} lines", flush=True)
            # Keep running for a few seconds to let caching complete
            time.sleep(10)
            break
        if elapsed > 600:
            print(f"\n[BUILD] TIMEOUT after {elapsed:.0f}s, {line_count} lines", flush=True)
            break
except Exception as e:
    print(f"\n[BUILD] Exception reading output: {e}", flush=True)
finally:
    rc = p.poll()
    if rc is None:
        p.terminate()
        p.wait()
    elapsed = time.time() - start
    print(f"\n[BUILD] Done after {elapsed:.0f}s, {line_count} lines, returncode={p.returncode}", flush=True)
    cache_dir = "/root/.cache/vllm/torch_compile_cache/"
    if os.path.isdir(cache_dir):
        total_files = 0
        for root, dirs, files in os.walk(cache_dir):
            total_files += len(files)
            if total_files > 100:
                print(f"[BUILD] Cache: {total_files}+ files (truncated)", flush=True)
                break
        else:
            print(f"[BUILD] Cache: {total_files} files", flush=True)
        # Show hash dirs
        for entry in sorted(os.listdir(cache_dir)):
            print(f"[BUILD]   hash: {entry}", flush=True)
    else:
        print("[BUILD] No cache directory found!", flush=True)