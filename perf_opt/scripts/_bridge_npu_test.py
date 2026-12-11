#!/usr/bin/env python3
"""Quick test: check if bridge agent has NPU access."""
import torch
import torch_npu

print(f"torch: {torch.__version__}")
print(f"NPU count: {torch.npu.device_count()}")
for i in range(min(4, torch.npu.device_count())):
    print(f"  Device {i}: {torch.npu.get_device_name(i)}")

# Simple tensor test
x = torch.randn(10, 10).npu()
y = x @ x.T
print(f"Tensor op: 10x10 @ 10x10 -> {y.shape} on {y.device}")
print("NPU_OK")