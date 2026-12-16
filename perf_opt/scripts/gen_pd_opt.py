#!/usr/bin/env python3
"""Optimized PD script generator with parameter sweep support.

Usage (on remote):
    python3 perf_opt/scripts/gen_pd_opt.py                        # default optimized config
    python3 perf_opt/scripts/gen_pd_opt.py --max-seqs 128 --batching 32768 --spec 2
    python3 perf_opt/scripts/gen_pd_opt.py --start                # generate + start
    python3 perf_opt/scripts/gen_pd_opt.py --down                 # kill all
"""

import os, sys, json, subprocess, argparse as ap

P = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test"
M = f"{P}/models/DeepSeek-V4-Flash-w8a8-npu16"
T = "/tmp/pd_tmux"

KE = json.dumps({
    "mooncake_protocol": "ascend",
    "prefill": {"dp_size": 1, "tp_size": 8},
    "decode":  {"dp_size": 1, "tp_size": 8},
})

AC = json.dumps({
    "ascend_compilation_config": {
        "enable_npugraph_ex": False,
        "enable_static_kernel": False,
    },
    "enable_cpu_binding": True,
    "enable_dsa_cp": True,
    "multistream_overlap_shared_expert": True,
})


def kc(role, rank, kv_port):
    return json.dumps({
        "kv_connector": "MooncakeConnector",
        "kv_buffer_device": "npu",
        "kv_role": role,
        "kv_parallel_size": 1,
        "kv_port": str(kv_port),
        "kv_rank": rank,
        "kv_buffer_size": 8_000_000_000.0,
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": json.loads(KE),
    })


def gen(max_seqs=128, batching=32768, spec=1, eager=True, gpu_util=0.92, max_model_len=32768):
    """Generate launch scripts with optimized parameters."""
    os.makedirs(T, exist_ok=True)

    configs = [
        # (name, role, port, devices, tp, dlp_port, kv_rank, kv_port, extra_seqs)
        ("prefill", "kv_producer", 8000, "0,1,2,3,4,5,6,7", 8, 9100, 0, 20001, max_seqs),
        ("decode",  "kv_consumer", 8001, "8,9,10,11,12,13,14,15", 8, 9200, 1, 20003, max_seqs),
    ]

    for name, role, port, devices, tp, dlp, kr, kvp, max_seqs_val in configs:
        sc = {"method": "mtp", "num_speculative_tokens": spec}
        if eager:
            sc["enforce_eager"] = True
        cc = json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"})
        kv_cfg = kc(role, kr, kvp)

        args = (
            f"{M} --host 0.0.0.0 --port {port} "
            f"--max-model-len {max_model_len} --max-num-batched-tokens {batching} "
            f"--served-model-name dsv4 --gpu-memory-utilization {gpu_util} "
            f"--max-num-seqs {max_seqs_val} --tensor-parallel-size {tp} "
            f"--data-parallel-size 1 --data-parallel-address localhost "
            f"--data-parallel-rpc-port {dlp} "
            f"--enable-expert-parallel --quantization ascend --block-size 128 "
            f"--speculative-config '{json.dumps(sc)}' "
            f"--compilation-config '{cc}' "
            f"--kv-transfer-config '{kv_cfg}' "
            f"--additional-config '{AC}' "
            f"--tokenizer-mode deepseek_v4 "
            f"--tool-call-parser deepseek_v4 "
            f"--enable-auto-tool-choice --reasoning-parser deepseek_v4"
        )

        script = f"""#!/bin/bash
set -e
export ASCEND_RT_VISIBLE_DEVICES={devices}
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_BUFFER_POOL=4:8
export MC_FORCE_TCP=0
export MC_HANDSHAKE_PORT=50051
export MC_LOG_LEVEL=WARNING
export TASK_QUEUE_ENABLE=1
export OMP_NUM_THREADS=10
cd {P}
echo "[{name}] Starting vllm serve NPU {devices} port {port} max_seqs={max_seqs_val} spec={spec} gpu_util={gpu_util}..."
exec vllm serve {args}
"""
        sp = f"{T}/launch_{name}.sh"
        with open(sp, "w") as f:
            f.write(script)
        os.chmod(sp, 0o755)
        print(f"[gen] {sp} ({len(script)} bytes)  max_seqs={max_seqs_val} batch={batching} spec={spec}")


def start_tmux():
    for name in ["prefill", "decode"]:
        sp = f"{T}/launch_{name}.sh"
        sn = f"pd_{name}"
        subprocess.run(f"tmux kill-session -t {sn} 2>/dev/null", shell=True)
        r = subprocess.run(
            f"tmux new-session -d -s {sn} 'bash {sp} 2>&1 | tee {T}/{name}.log'",
            shell=True, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"[tmux] {sn} started")
        else:
            print(f"[tmux] {sn} FAILED: {r.stderr}")


def down():
    for name in ["prefill", "decode"]:
        subprocess.run(f"tmux kill-session -t pd_{name} 2>/dev/null", shell=True)
    subprocess.run(f"python3 {P}/perf_opt/scripts/_kill_vllm.py", shell=True)
    print("[down] PD sessions killed")


if __name__ == "__main__":
    p = ap.ArgumentParser(description="Optimized PD generator")
    p.add_argument("--max-seqs", type=int, default=128)
    p.add_argument("--batching", type=int, default=32768, help="max-num-batched-tokens")
    p.add_argument("--spec", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--gpu-util", type=float, default=0.92)
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--no-eager", action="store_true")
    p.add_argument("--start", action="store_true")
    p.add_argument("--down", action="store_true")
    a = p.parse_args()

    if a.down:
        down()
    else:
        gen(max_seqs=a.max_seqs, batching=a.batching, spec=a.spec,
            eager=not a.no_eager, gpu_util=a.gpu_util, max_model_len=a.max_model_len)
        if a.start:
            start_tmux()