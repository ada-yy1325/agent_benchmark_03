#!/usr/bin/env python3
"""Minimal DSV4 load test. Run via exec to see exact failure point."""
import os, sys, json, asyncio, time

MODEL = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test/models/DeepSeek-V4-Flash-w8a8-npu16"

import torch._functorch.config as _fcfg
_fcfg.enable_autograd_cache = False
_fcfg.bypass_autograd_cache_key = True

os.environ.setdefault("OMP_PROC_BIND", "false")
os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HCCL_BUFFSIZE", "1024")
os.environ.setdefault("TASK_QUEUE_ENABLE", "1")
os.environ.setdefault("HCCL_OP_EXPANSION_MODE", "AIV")
os.environ.setdefault("VLLM_ASCEND_ENABLE_FLASHCOMM1", "1")
os.environ.setdefault("HCCL_INTRA_ROCE_ENABLE", "1")
os.environ.setdefault("ASCEND_BUFFER_POOL", "4:8")
os.environ.setdefault("COMBINED_ENABLE", "1")
os.environ.setdefault("ACL_OP_COMPILER_CACHE_MODE", "enable")
os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"  # Required by vLLM 0.23.0 for YaRN > config max_position_embeddings

spec_cfg = {"num_speculative_tokens": 1, "method": "mtp", "enforce_eager": True}
additional = json.dumps({
    "ascend_compilation_config": {"enable_npugraph_ex": False, "enable_static_kernel": False},
    "enable_cpu_binding": True, "enable_dsa_cp": True, "multistream_overlap_shared_expert": True,
}, separators=(",", ":"))

cli = [
    MODEL, "--host", "0.0.0.0", "--port", "8000",
    "--max-model-len", "133120", "--max-num-batched-tokens", "8192",
    "--served-model-name", "dsv4", "--gpu-memory-utilization", "0.9",
    "--max-num-seqs", "64", "--data-parallel-size", "1", "--tensor-parallel-size", "8",
    "--speculative-config", json.dumps(spec_cfg, separators=(",", ":")),
    "--compilation-config", '{"cudagraph_mode": "FULL_DECODE_ONLY"}',
    "--additional-config", additional,
]

print(f"[step_c] CLI prepared ({len(cli)} args)", flush=True)
t0 = time.time()

try:
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
    p = FlexibleArgumentParser(description="vLLM")
    p = make_arg_parser(p)
    a = p.parse_args(cli)
    validate_parsed_serve_args(a)
    print(f"[step_c] Args OK ({time.time()-t0:.1f}s)", flush=True)
except Exception as e:
    print(f"[step_c] ARGS FAIL: {e}", flush=True)
    sys.exit(1)

print(f"[step_c] Starting vLLM server...", flush=True)
try:
    from vllm.entrypoints.openai.api_server import run_server
    asyncio.run(run_server(a))
except Exception as e:
    print(f"[step_c] SERVER FAIL: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)