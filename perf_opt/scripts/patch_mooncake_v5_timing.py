#!/usr/bin/env python3
"""V5: add microsecond-precision timing to Mooncake connector on D-side.

Adds time.perf_counter() measurements at these key points:
1. update_state_after_alloc (request enters scheduler)
2. build_connector_meta (request metadata built)
3. process_pulling_result (CPU->NPU copy start/end)
4. After CPU->NPU copy (measure total copy time)
"""

import sys

TARGET = "/opt/mamba/lib/python3.13/site-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"

with open(TARGET) as f:
    content = f.read()

patches = 0

# ── Patch 1: verify import time ──
if "import time" not in content:
    print("ERROR: 'import time' not found!")
    sys.exit(1)
patches += 1
print("Patch 1: 'import time' verified")

# ── Patch 2: update_state_after_alloc - add _t_uaa_start ──
old_uaa = '''    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        params = request.kv_transfer_params'''

new_uaa = '''    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        _t_uaa_start = time.perf_counter()
        params = request.kv_transfer_params'''

if old_uaa in content:
    content = content.replace(old_uaa, new_uaa)
    patches += 1
    print("Patch 2: added timing to update_state_after_alloc")
else:
    print("WARNING: Patch 2 marker not found")

# ── Patch 3: log timing at end of do_remote_prefill branch ──
old_uaa_end = '''                self._reqs_need_recv[request.request_id] = (request, local_block_ids)
            else:'''

new_uaa_end = '''                self._reqs_need_recv[request.request_id] = (request, local_block_ids)
                _t_uaa_end = time.perf_counter()
                logger.info(
                    "PD_V5_TIMING D_update_state_after_alloc req=%s tid=%s dur=%.6fs",
                    request.request_id, params.get("transfer_id","?"),
                    _t_uaa_end - _t_uaa_start,
                )
            else:'''

if old_uaa_end in content:
    content = content.replace(old_uaa_end, new_uaa_end)
    patches += 1
    print("Patch 3: added timing log at end of do_remote_prefill")
else:
    print("WARNING: Patch 3 marker not found")

# ── Patch 4: build_connector_meta timing ──
old_bcm = '''    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = MooncakeConnectorMetadata()

        # Loop through scheduled reqs and convert to PullReqMeta.
        if not self.is_kv_producer:
            for req_id, (req, block_ids) in self._reqs_need_recv.items():'''

new_bcm = '''    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        _t_bcm_start = time.perf_counter()
        meta = MooncakeConnectorMetadata()

        # Loop through scheduled reqs and convert to PullReqMeta.
        if not self.is_kv_producer:
            for req_id, (req, block_ids) in self._reqs_need_recv.items():
                logger.info(
                    "PD_V5_TIMING D_build_connector_meta req=%s tid=%s t=%.6f",
                    req_id, (req.kv_transfer_params or {}).get("transfer_id","?"),
                    _t_bcm_start,
                )'''

if old_bcm in content:
    content = content.replace(old_bcm, new_bcm)
    patches += 1
    print("Patch 4: added timing to build_connector_meta")
else:
    print("WARNING: Patch 4 marker not found")

# ── Patch 5: before CPU->NPU copy ──
old_copy_start = '''            if getattr(self, '_cpu_shadow_buffers', None):
                import torch
                for req_id in ok_reqs:'''

new_copy_start = '''            if getattr(self, '_cpu_shadow_buffers', None):
                _t_copy_global = time.perf_counter()
                import torch
                for req_id in ok_reqs:
                    _t_copy_req = time.perf_counter()'''

if old_copy_start in content:
    content = content.replace(old_copy_start, new_copy_start)
    patches += 1
    print("Patch 5: added timing before CPU->NPU copy")
else:
    print("WARNING: Patch 5 marker not found")

# ── Patch 6: after CPU->NPU copy ──
old_copy_end = '''                            logger.info(
                                "PD fix D-side: CPU->NPU copy done for %s n_blks=%d",
                                req_id, len(blk_set)
                            )'''

new_copy_end = '''                            _t_copy_done = time.perf_counter()
                            logger.info(
                                "PD_V5_TIMING D_CPU_NPU_copy req=%s n_blks=%d dur=%.6fs",
                                req_id, len(blk_set), _t_copy_done - _t_copy_req,
                            )
                            logger.info(
                                "PD fix D-side: CPU->NPU copy done for %s n_blks=%d",
                                req_id, len(blk_set)
                            )'''

if old_copy_end in content:
    content = content.replace(old_copy_end, new_copy_end)
    patches += 1
    print("Patch 6: added timing after CPU->NPU copy")
else:
    print("WARNING: Patch 6 marker not found")

# ── Write back ──
if patches >= 5:
    with open(TARGET, "w") as f:
        f.write(content)
    print(f"\n✓ Applied {patches} timing patches to {TARGET}")
else:
    print(f"\n⚠ Only {patches} patches applied (need >= 5). File NOT modified.")
    sys.exit(1)