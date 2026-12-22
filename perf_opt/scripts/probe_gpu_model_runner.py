#!/usr/bin/env python3
"""Probe gpu_model_runner.py structure to prepare V6 timing patch.

Reads the target file and prints the execute_model method signature
and key surrounding context (graph capture, model forward, etc.)
"""

import os
import re
import sys

TARGET = "/opt/mamba/lib/python3.13/site-packages/vllm/v1/worker/gpu_model_runner.py"

if not os.path.exists(TARGET):
    # Try alternate path
    alt = "/opt/mamba/lib/python3.13/site-packages/vllm/v1/worker/gpu/model_runner.py"
    if os.path.exists(alt):
        TARGET = alt
    else:
        # Find the file
        base = "/opt/mamba/lib/python3.13/site-packages/vllm"
        for root, dirs, files in os.walk(base):
            for f in files:
                if f == "gpu_model_runner.py":
                    TARGET = os.path.join(root, f)
                    break
        if not os.path.exists(TARGET):
            print(f"ERROR: gpu_model_runner.py not found under {base}")
            sys.exit(1)

print(f"=== TARGET: {TARGET} ===\n")

with open(TARGET) as f:
    lines = f.readlines()

total = len(lines)
print(f"Total lines: {total}\n")

# ── Find execute_model definition ──
print("=== execute_model METHOD(S) ===")
for i, line in enumerate(lines):
    if "def execute_model" in line:
        # Print surrounding context
        start = max(0, i - 3)
        end = min(total, i + 50)
        print(f"--- Line {i+1} ---")
        for j in range(start, end):
            marker = ">>>" if j == i else "   "
            print(f"{marker} {j+1:5d}: {lines[j].rstrip()}")
        print()

# ── Find CUDA graph related code ──
print("=== CUDA GRAPH / GRAPH CAPTURE ===")
for i, line in enumerate(lines):
    if re.search(r'(cuda.?graph|graph.?capture|graph.?runner|_graph_|CUDAGraph)', line, re.I):
        ctx_start = max(0, i - 1)
        ctx_end = min(total, i + 3)
        print(f"--- Line {i+1} ---")
        for j in range(ctx_start, ctx_end):
            marker = ">>>" if j == i else "   "
            print(f"{marker} {j+1:5d}: {lines[j].rstrip()}")
        print()

# ── Find model forward calls ──
print("=== MODEL FORWARD / self.model( ===")
for i, line in enumerate(lines):
    if re.search(r'self\.(model|_model|compiled_graph)\s*\(', line):
        ctx_start = max(0, i - 2)
        ctx_end = min(total, i + 3)
        print(f"--- Line {i+1} ---")
        for j in range(ctx_start, ctx_end):
            marker = ">>>" if j == i else "   "
            print(f"{marker} {j+1:5d}: {lines[j].rstrip()}")
        print()

# ── Find sampling ──
print("=== SAMPLING / self.sampler ===")
for i, line in enumerate(lines):
    if re.search(r'self\.sampler?\s*\(', line):
        ctx_start = max(0, i - 2)
        ctx_end = min(total, i + 3)
        print(f"--- Line {i+1} ---")
        for j in range(ctx_start, ctx_end):
            marker = ">>>" if j == i else "   "
            print(f"{marker} {j+1:5d}: {lines[j].rstrip()}")
        print()

# ── Find time / perf_counter imports ──
print("=== TIME IMPORT ===")
for i, line in enumerate(lines):
    if re.search(r'import\s+time', line):
        print(f"Line {i+1}: {line.rstrip()}")

print("\n=== DONE ===")