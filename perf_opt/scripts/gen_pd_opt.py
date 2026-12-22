#!/usr/bin/env python3
"""Optimized PD script generator with multi-node support.

Usage (on remote):
    # 1P+1D (16 cards, TP=8 each)
    python3 perf_opt/scripts/gen_pd_opt.py --num-p 1 --num-d 1 --start

    # 2P+2D (32 cards, TP=8 each)
    python3 perf_opt/scripts/gen_pd_opt.py --num-p 2 --num-d 2 --total-cards 32 --start

    # 2P+1D (24 cards, TP=8 each)
    python3 perf_opt/scripts/gen_pd_opt.py --num-p 2 --num-d 1 --total-cards 24 --start
"""

import os, sys, json, subprocess, time, argparse as ap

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


def _cards_for_node(node_idx, tp_size=8):
    """Return device string for a given node index, e.g. '0,1,2,3,4,5,6,7'."""
    start = node_idx * tp_size
    end = start + tp_size
    return ",".join(str(i) for i in range(start, end))


def gen(max_seqs=96, batching=24576, spec=1, eager=True, gpu_util=0.9,
        max_model_len=16384, num_prefill=1, num_decode=1, tp_size=8):
    """Generate launch scripts for N prefill + M decode nodes."""
    os.makedirs(T, exist_ok=True)

    configs = []
    kv_rank = 0

    # Prefill nodes (kv_producer)
    base_port = 8000
    base_kv_port = 20001
    for i in range(num_prefill):
        devices = _cards_for_node(i, tp_size)
        configs.append((
            f"prefill_{i}", "kv_producer", base_port + i, devices,
            tp_size, 9100 + i * 10, kv_rank, base_kv_port + i * 10, max_seqs
        ))
        kv_rank += 1

    # Decode nodes (kv_consumer)
    base_port = 8100
    base_kv_port = 21001
    for i in range(num_decode):
        node_idx = num_prefill + i
        devices = _cards_for_node(node_idx, tp_size)
        configs.append((
            f"decode_{i}", "kv_consumer", base_port + i, devices,
            tp_size, 9200 + i * 10, kv_rank, base_kv_port + i * 10, max_seqs
        ))
        kv_rank += 1

    for name, role, port, devices, tp, dlp, kr, kvp, max_seqs_val in configs:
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
        )

        # MTP speculative config (spec >= 0 means use MTP; spec < 0 means disable entirely)
        if spec >= 0:
            sc = {"method": "mtp", "num_speculative_tokens": spec}
            if eager:
                sc["enforce_eager"] = True
            args += f"--speculative-config '{json.dumps(sc)}' "
        elif eager:
            # Without MTP, still enforce eager to avoid NPU graph compilation (~4s)
            args += "--enforce-eager "

        args += (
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

    # Generate proxy config
    prefill_urls = [f"http://127.0.0.1:{8000 + i}" for i in range(num_prefill)]
    decode_urls  = [f"http://127.0.0.1:{8100 + i}" for i in range(num_decode)]
    proxy_config = {
        "prefill_urls": prefill_urls,
        "decode_urls":  decode_urls,
        "num_prefill": num_prefill,
        "num_decode":  num_decode,
        "tp_size": tp_size,
    }
    cp = f"{T}/proxy_config.json"
    with open(cp, "w") as f:
        json.dump(proxy_config, f, indent=2)
    print(f"[gen] {cp} -> P={prefill_urls} D={decode_urls}")


def start_tmux(num_prefill=1, num_decode=1, stagger=False):
    names = []
    for i in range(num_prefill):
        names.append(("prefill", i))
    for i in range(num_decode):
        names.append(("decode", i))

    for role, idx in names:
        sp = f"{T}/launch_{role}_{idx}.sh"
        sn = f"pd_{role}_{idx}"
        subprocess.run(f"tmux kill-session -t {sn} 2>/dev/null", shell=True)
        r = subprocess.run(
            f"tmux new-session -d -s {sn} 'bash {sp} 2>&1 | tee {T}/{role}_{idx}.log'",
            shell=True, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"[tmux] {sn} started")
        else:
            print(f"[tmux] {sn} FAILED: {r.stderr}")

        # If staggering, wait for this instance to be fully ready before
        # starting the next one (avoid disk I/O contention during weight loading)
        if stagger and role == "prefill":
            log_path = f"{T}/{role}_{idx}.log"
            # Truncate old log so we don't match stale "startup complete"
            open(log_path, "w").close()
            print(f"[stagger] waiting for {sn} to finish loading weights...")
            waited = 0
            while waited < 3600:  # 1 hour timeout
                try:
                    with open(log_path) as f:
                        content = f.read()
                    if "startup complete" in content or "Application startup complete" in content:
                        print(f"[stagger] {sn} ready after {waited}s")
                        break
                except FileNotFoundError:
                    pass
                time.sleep(5)
                waited += 5
            else:
                print(f"[stagger] WARNING: {sn} not ready after 1h, proceeding anyway")


def down(num_prefill=1, num_decode=1):
    names = []
    for i in range(num_prefill):
        names.append(f"prefill_{i}")
    for i in range(num_decode):
        names.append(f"decode_{i}")
    for name in names:
        subprocess.run(f"tmux kill-session -t pd_{name} 2>/dev/null", shell=True)
    subprocess.run(f"python3 {P}/perf_opt/scripts/_kill_vllm.py", shell=True)
    print("[down] PD sessions killed")


if __name__ == "__main__":
    p = ap.ArgumentParser(description="Multi-node PD generator")
    p.add_argument("--max-seqs", type=int, default=96)
    p.add_argument("--batching", type=int, default=16384)
    p.add_argument("--spec", type=int, default=1, choices=[0, 1, 2, 3], 
                   help="Number of MTP speculative tokens (0=effectively off)")
    p.add_argument("--mtp-off", action="store_true",
                   help="Disable MTP speculative decoding entirely")
    p.add_argument("--gpu-util", type=float, default=0.9)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--tp-size", type=int, default=8)
    p.add_argument("--num-p", "--num-prefill", type=int, default=1, dest="num_prefill")
    p.add_argument("--num-d", "--num-decode", type=int, default=1, dest="num_decode")
    p.add_argument("--total-cards", type=int, default=None)
    p.add_argument("--no-eager", action="store_true")
    p.add_argument("--start", action="store_true")
    p.add_argument("--stagger", action="store_true", help="Start prefill first, wait for it to load, then start decode")
    p.add_argument("--down", action="store_true")
    a = p.parse_args()

    tp = a.tp_size
    total_needed = (a.num_prefill + a.num_decode) * tp
    if a.total_cards:
        if total_needed > a.total_cards:
            print(f"[ERROR] Need {total_needed} cards but {a.total_cards} available")
            sys.exit(1)
    print(f"[info] {a.num_prefill}P + {a.num_decode}D (TP{tp}) = {total_needed} cards")

    if a.down:
        down(num_prefill=a.num_prefill, num_decode=a.num_decode)
    else:
        spec_val = -1 if a.mtp_off else a.spec
        gen(max_seqs=a.max_seqs, batching=a.batching, spec=spec_val,
            eager=not a.no_eager, gpu_util=a.gpu_util, max_model_len=a.max_model_len,
            num_prefill=a.num_prefill, num_decode=a.num_decode, tp_size=tp)
        if a.start:
            start_tmux(num_prefill=a.num_prefill, num_decode=a.num_decode, stagger=a.stagger)
