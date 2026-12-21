#!/usr/bin/env python3
"""Deploy standalone (non-PD) vLLM for baseline comparison."""
import json, os, subprocess

P = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test"
M = f"{P}/models/DeepSeek-V4-Flash-w8a8-npu16"

SC = json.dumps({"method": "mtp", "num_speculative_tokens": 1, "enforce_eager": True})
CC = json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"})
AC = json.dumps({
    "ascend_compilation_config": {
        "enable_npugraph_ex": False,
        "enable_static_kernel": False,
    },
    "enable_cpu_binding": True,
    "enable_dsa_cp": True,
    "multistream_overlap_shared_expert": True,
})

DEVICES = "0,1,2,3,4,5,6,7"
PORT = 8000

args = (
    f"{M} --host 0.0.0.0 --port {PORT} "
    f"--max-model-len 16384 --max-num-batched-tokens 24576 "
    f"--served-model-name dsv4 --gpu-memory-utilization 0.90 "
    f"--max-num-seqs 128 --tensor-parallel-size 8 "
    f"--data-parallel-size 1 --data-parallel-address localhost "
    f"--data-parallel-rpc-port 9100 "
    f"--enable-expert-parallel --quantization ascend --block-size 128 "
    f"--speculative-config '{SC}' "
    f"--compilation-config '{CC}' "
    f"--additional-config '{AC}' "
    f"--tokenizer-mode deepseek_v4 "
    f"--tool-call-parser deepseek_v4 "
    f"--enable-auto-tool-choice --reasoning-parser deepseek_v4"
)

script = f"""#!/bin/bash
set -e
export ASCEND_RT_VISIBLE_DEVICES={DEVICES}
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_BUFFER_POOL=4:8
export OMP_NUM_THREADS=10
export TASK_QUEUE_ENABLE=1
cd {P}
echo "[standalone] Starting non-PD vLLM on devices {DEVICES}..."
exec vllm serve {args}
"""

sp = "/tmp/launch_standalone.sh"
with open(sp, "w") as f:
    f.write(script)
os.chmod(sp, 0o755)
print(f"[standalone] script -> {sp} ({len(script)} bytes)")

# Kill old sessions
for s in ["pd_prefill", "pd_decode", "pd_prefill_0", "pd_decode_0", "pd_bench_v11v", "pd_bench_80",
         "pd_bench_72", "pd_bench_v8_repeat", "standalone"]:
    subprocess.run(f"tmux kill-session -t {s} 2>/dev/null", shell=True)
subprocess.run(f"python3 {P}/perf_opt/scripts/_kill_vllm.py", shell=True)
subprocess.run("pkill -f pd_proxy 2>/dev/null", shell=True)

# Start standalone
r = subprocess.run(
    f"tmux new-session -d -s standalone 'bash {sp} 2>&1 | tee /tmp/standalone.log'",
    shell=True, capture_output=True, text=True)
if r.returncode == 0:
    print("[standalone] tmux standalone started")
else:
    print(f"[standalone] FAILED: {r.stderr}")