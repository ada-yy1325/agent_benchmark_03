#!/usr/bin/env python3
"""Step C: MTP load verification on quant-test (W8A8-npu16, TP8, MTP=1)."""
import os, sys, time

os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"

import torch._functorch.config as _fc
_fc.enable_autograd_cache = False

MODEL = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test/models/DeepSeek-V4-Flash-w8a8-npu16"

print(f"[{time.ctime()}] Step C MTP test start, model={MODEL}", flush=True)

try:
    from vllm import LLM
    print("[import] vLLM imported", flush=True)

    llm = LLM(
        model=MODEL,
        max_model_len=133120,
        tensor_parallel_size=8,
        speculative_config={"num_speculative_tokens": 1, "method": "mtp"},
        enforce_eager=True,
        trust_remote_code=True,
    )
    print("[OK] MTP LOAD SUCCESS", flush=True)

    # Smoke test: generate a few tokens
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0, max_tokens=10)
    out = llm.generate(["Hello, world!"], sampling_params=sp)
    print(f"[smoke] output: {out[0].outputs[0].text!r}", flush=True)
    print("[DONE] All checks passed.", flush=True)

except Exception as e:
    print(f"[FAIL] {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)