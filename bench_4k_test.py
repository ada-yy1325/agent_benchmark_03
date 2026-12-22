#!/usr/bin/env python3
"""Run a single 4K-prompt benchmark against the PD proxy and measure timing."""
import httpx, time

def test(prompt_text, label, max_tokens=100):
    t0 = time.perf_counter()
    resp = httpx.post(
        "http://127.0.0.1:8002/v1/chat/completions",
        json={"model": "dsv4", "messages": [{"role": "user", "content": prompt_text}], "max_tokens": max_tokens},
        timeout=600,
    )
    t1 = time.perf_counter()
    data = resp.json()
    usage = data.get("usage", {})
    pt = usage.get("prompt_tokens", "?")
    ct = usage.get("completion_tokens", "?")
    out = data["choices"][0]["message"]["content"][:200]
    print(f"[{label}] client_total={t1-t0:.3f}s prompt_tokens={pt} completion_tokens={ct}")
    print(f"[{label}] output: {out}")
    return t1 - t0

# warmup
print("WARMUP1: sending...")
test("Say hi in 3 words.", "warmup1", 10)
time.sleep(1)

print("WARMUP2: sending...")
test("Count from 1 to 5.", "warmup2", 20)
time.sleep(1)

# 4K prompt
paragraphs = [
    "The field of artificial intelligence has seen remarkable progress in recent years. Deep learning models have revolutionized natural language processing.",
    "Researchers are working on improving model efficiency and reducing computational costs. Quantization allows large models to run on resource-constrained hardware.",
    "Python is the de facto language for machine learning with libraries like PyTorch, TensorFlow, and JAX.",
    "The attention mechanism is fundamental to transformers, weighing token importance in input sequences.",
]
prompt_4k = (". ".join(paragraphs) + ". ") * 100
print(f"BENCH: prompt={len(prompt_4k)} chars")
total = test(prompt_4k, "bench_4k", 50)
print(f"BENCH TOTAL: {total:.3f}s")
