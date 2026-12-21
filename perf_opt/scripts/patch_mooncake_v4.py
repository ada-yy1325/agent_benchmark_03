#!/usr/bin/env python3
"""V4: Optimize Mooncake CPU→NPU copy by merging contiguous blocks.

Problem: For 4K input with 16 blocks, the original copy loop does
48 layers × 16 blocks = 768 small DMA transfers.
Each DMA has ~1ms overhead → ~768ms total.

Fix: Blocks are contiguous (vLLM allocates them sequentially for
new requests). Sort and merge into 1 large copy per layer:
48 layers × 1 copy = 48 DMA transfers → ~48ms total.

Savings: ~720ms on D-side first-token latency.
"""
import re
import sys

MOONCAKE_PATH = (
    "/opt/mamba/lib/python3.13/site-packages/vllm/distributed/"
    "kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"
)

OLD_CODE = """                            # Copy each block across all layers
                            for layer_idx, (cpu_buf, npu_tensor) in enumerate(
                                zip(self._cpu_shadow_buffers, self._registered_tensors)
                            ):
                                if npu_tensor is None or layer_idx >= len(self.block_len_per_layer):
                                    continue
                                block_len = self.block_len_per_layer[layer_idx]
                                for blk_id in blk_set:
                                    if blk_id >= npu_tensor.shape[0]:
                                        continue
                                    src_off = blk_id * block_len
                                    dst_off = blk_id * block_len
                                    end = min(
                                        src_off + block_len,
                                        cpu_buf.numel(),
                                        npu_tensor.nbytes,
                                    )
                                    copy_len = max(0, end - src_off)
                                    if copy_len > 0:
                                        npu_view = npu_tensor.view(torch.uint8)[dst_off:dst_off + copy_len]
                                        cpu_view = cpu_buf[src_off:src_off + copy_len]
                                        npu_view.copy_(cpu_view)"""

NEW_CODE = """                            # V4 opt: merge contiguous blocks into single copy per layer
                            sorted_blks = sorted(blk_set)
                            ranges = []
                            if sorted_blks:
                                rs = sorted_blks[0]
                                re = rs
                                for b in sorted_blks[1:]:
                                    if b == re + 1:
                                        re = b
                                    else:
                                        ranges.append((rs, re))
                                        rs = re = b
                                ranges.append((rs, re))
                            for layer_idx, (cpu_buf, npu_tensor) in enumerate(
                                zip(self._cpu_shadow_buffers, self._registered_tensors)
                            ):
                                if npu_tensor is None or layer_idx >= len(self.block_len_per_layer):
                                    continue
                                block_len = self.block_len_per_layer[layer_idx]
                                for start_blk, end_blk in ranges:
                                    if start_blk >= npu_tensor.shape[0]:
                                        continue
                                    max_blk = min(end_blk, npu_tensor.shape[0] - 1,
                                                  (cpu_buf.numel() // block_len) - 1,
                                                  (npu_tensor.nbytes // block_len) - 1)
                                    if max_blk < start_blk:
                                        continue
                                    src_start = start_blk * block_len
                                    copy_len = (max_blk - start_blk + 1) * block_len
                                    byte_end = min(src_start + copy_len, cpu_buf.numel(), npu_tensor.nbytes)
                                    copy_len = max(0, byte_end - src_start)
                                    if copy_len > 0:
                                        npu_tensor.view(torch.uint8)[src_start:src_start+copy_len].copy_(
                                            cpu_buf[src_start:src_start+copy_len])"""


def main():
    with open(MOONCAKE_PATH, "r") as f:
        content = f.read()

    if OLD_CODE not in content:
        print("ERROR: old code pattern not found in mooncake_connector.py")
        print("Checking if already patched...")
        if "V4 opt" in content:
            print("Already patched! Skipping.")
            return 0
        # Try to find similar pattern
        idx = content.find("Copy each block across all layers")
        if idx >= 0:
            print(f"Found keyword at byte {idx}")
            print(repr(content[idx : idx + 200]))
        sys.exit(1)

    content = content.replace(OLD_CODE, NEW_CODE)

    with open(MOONCAKE_PATH, "w") as f:
        f.write(content)

    print("PATCHED OK: merged contiguous block copies (V4 optimization)")

    # Verify
    with open(MOONCAKE_PATH, "r") as f:
        verify = f.read()
    if "V4 opt" in verify:
        print("Verification OK")
    else:
        print("Verification FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()