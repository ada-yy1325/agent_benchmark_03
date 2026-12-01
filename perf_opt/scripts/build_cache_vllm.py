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

print(f"Building compile cache with mode=1, cudagraph=NONE...")
print(f"compilation-config: {cc}")
sys.stdout.flush()

p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     text=True, bufsize=1)
start = time.time()
last_line = ""
try:
    for line in p.stdout:
        last_line = line.rstrip()
        elapsed = time.time() - start
        if "Uvicorn running" in line or "Application startup complete" in line:
            print(f"\n[BUILD] Server started in {elapsed:.0f}s")
            break
        if elapsed > 600:
            print(f"\n[BUILD] Timeout after {elapsed:.0f}s. Last: {last_line[:200]}")
            break
        if int(elapsed) % 30 == 0 and int(elapsed) > 0:
            print(f"[{elapsed:.0f}s] {last_line[:150]}")
finally:
    p.terminate()
    p.wait()
    elapsed = time.time() - start
    print(f"\n[BUILD] Done after {elapsed:.0f}s.")
    cache_dir = "/root/.cache/vllm/torch_compile_cache/"
    if os.path.isdir(cache_dir):
        total_files = 0
        for root, dirs, files in os.walk(cache_dir):
            total_files += len(files)
            if total_files > 100:
                print(f"[BUILD] Cache: {total_files}+ files (truncated)")
                break
        else:
            print(f"[BUILD] Cache: {total_files} files")
    else:
        print("[BUILD] No cache directory found!")