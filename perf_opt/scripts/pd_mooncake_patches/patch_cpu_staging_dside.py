#!/usr/bin/env python3
"""Patch mooncake_connector.py: D-side CPU staging for KV receive.

Problem: Mooncake engine's TCP transport cannot write to NPU device memory —
readBody fails with "Bad address" (EFAULT) on the receive (D) side.
P-side CPU staging (patch_cpu_staging_v2.py) fixes the send side, but
receive still fails.

Fix: On D-side, register CPU shadow buffers with the engine instead of
NPU buffers. After the engine receives data into CPU memory, copy CPU→NPU.
"""

import shutil

C = "/opt/mamba/lib/python3.13/site-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"

# Backup
shutil.copy2(C, C + ".bak_dside_staging")
src = open(C).read()

# ── Patch 1: register_kv_caches — D-side CPU shadow registration ──
# Insert after the batch_register_memory call: if consumer, register CPU buffers
old1 = """        ret_value = self.engine.batch_register_memory(kv_data_ptrs, kv_data_lens)
        if ret_value != 0:
            raise RuntimeError("Mooncake batch memory registration failed.")"""

new1 = """        # PD fix D-side CPU staging:
        # On consumer (D) side, Mooncake TCP transport cannot write to NPU memory.
        # Register CPU shadow buffers instead; copy CPU->NPU after receive.
        if self.is_kv_consumer:
            import torch
            logger.info("PD fix D-side: allocating CPU shadow buffers for KV receive")
            self._cpu_shadow_buffers = []
            cpu_ptrs = []
            cpu_lens = []
            self._cpu_ptr_to_npu_tensor = {}
            self._npu_ptr_of_cpu_shadow = {}
            cpu_offset = 0
            for idx, (npu_ptr, length) in enumerate(zip(kv_data_ptrs, kv_data_lens)):
                cpu_buf = torch.empty(length, dtype=torch.uint8, pin_memory=True)
                self._cpu_shadow_buffers.append(cpu_buf)
                cpu_addr = cpu_buf.data_ptr()
                cpu_ptrs.append(cpu_addr)
                cpu_lens.append(length)
                npu_tensor = self._registered_tensors[idx] if idx < len(self._registered_tensors) else None
                self._cpu_ptr_to_npu_tensor[cpu_addr] = npu_tensor
                self._npu_ptr_of_cpu_shadow[cpu_addr] = npu_ptr
                logger.debug(
                    "PD fix D-side: shadow buf #%d npu=0x%x -> cpu=0x%x len=%d",
                    idx, npu_ptr, cpu_addr, length
                )
            # Register CPU buffers with engine (instead of NPU)
            ret_value = self.engine.batch_register_memory(cpu_ptrs, cpu_lens)
            if ret_value != 0:
                raise RuntimeError("Mooncake batch memory registration (CPU staging) failed.")
            # Use CPU addresses for transfer metadata
            self.kv_caches_base_addr = cpu_ptrs
            self.seen_base_addresses = cpu_ptrs
            logger.info("PD fix D-side: CPU shadow buffers registered, kv_caches_base_addr updated")
        else:
            ret_value = self.engine.batch_register_memory(kv_data_ptrs, kv_data_lens)
            if ret_value != 0:
                raise RuntimeError("Mooncake batch memory registration failed.")"""

assert old1 in src, "Patch D-side: old1 MISSING (batch_register_memory)"
src = src.replace(old1, new1, 1)

# ── Patch 2: process_pulling_result — copy CPU→NPU after receive ──
old2 = """        if ok_reqs:
            logger.debug("pulling kv_caches for %s finished", ok_reqs)"""

new2 = """        if ok_reqs:
            logger.debug("pulling kv_caches for %s finished", ok_reqs)
            # PD fix D-side CPU staging: copy CPU shadow -> NPU after receive.
            # local_block_ids is list[list[int]]: outer=groups, inner=block indices
            if getattr(self, '_cpu_shadow_buffers', None):
                import torch
                for req_id in ok_reqs:
                    pull_meta = pull_metas[req_id]
                    block_id_groups: list[list[int]] = pull_meta.local_block_ids
                    if block_id_groups:
                        try:
                            # Flatten: collect all unique block indices
                            blk_set = set()
                            for grp in block_id_groups:
                                for b in grp:
                                    blk_set.add(int(b))
                            # Copy each block across all layers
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
                                        npu_view.copy_(cpu_view)
                            logger.debug(
                                "PD fix D-side: CPU->NPU copy done for %s n_blks=%d",
                                req_id, len(blk_set)
                            )
                        except Exception as e:
                            logger.warning(
                                "PD fix D-side: CPU->NPU copy failed for %s: %s", req_id, e
                            )"""

assert old2 in src, "Patch D-side: old2 MISSING (ok_reqs)"
src = src.replace(old2, new2, 1)

with open(C, "w") as f:
    f.write(src)

print("D-SIDE CPU STAGING APPLIED")
print("Backup:", C + ".bak_dside_staging")