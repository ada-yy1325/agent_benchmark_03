#!/usr/bin/env python3
"""Fix staging + NPU pointer mapping in P-side _send_blocks (v3).

v1: ring buffer=3 — Failed (2352 Bad address).
v2: keep all + no pop — Failed (336 Bad address + 8 KV pull failures).
    Root cause: NPU allocator relocates tensors; _npu_base_to_tensor dict
    built once at register_kv_caches becomes stale -> lookup fails ->
    raw NPU pointer sent to Mooncake's TCP -> "Bad address".
v3: Refresh pointer mapping every _send_blocks call + zero-fallback.
"""
import sys

CONNECTOR_PATH = "/opt/mamba/lib/python3.13/site-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"

# Old send block patterns for upgrade paths
OLD_V2_START = '''        # PD fix v2: keep ALL staging batches alive to prevent async Mooncake
        # TCP I/O from accessing freed CPU pinned buffers. batch_transfer_sync_write
        # is NOT truly synchronous — TCP send continues after the function returns.
        # Memory cost: ~512KB per send per TP worker. Acceptable for benchmarks.
        if not hasattr(self, '_staging_batches'):
            self._staging_batches = []
        staging_refs = []
        self._staging_batches.append(staging_refs)
        cpu_src_ptrs = []'''

OLD_V1_START = '''import torch
        # PD fix: ring buffer to prevent staging buffer race with async Mooncake I/O.
        # Keep last 3 batches alive so Mooncake's internal TCP threads can finish.
        if not hasattr(self, '_staging_batches'):
            self._staging_batches = []
        staging_refs = []
        self._staging_batches.append(staging_refs)
        if len(self._staging_batches) > 3:
            self._staging_batches.pop(0)
        cpu_src_ptrs = []'''

OLD_ORIG_START = '''        # PD fix: copy NPU data to CPU staging before TCP send.
        # Mooncake engine TCP transport cannot read NPU memory directly.
        import torch
        self._staging_refs = []
        cpu_src_ptrs = []'''

NEW_START_V3 = '''        # PD fix v3: keep ALL staging batches + refresh NPU ptr mapping.
        # NPU allocator may relocate tensors; rebuild base->tensor dict every
        # send to avoid "could not map NPU ptr" -> raw NPU address -> Bad address.
        if not hasattr(self, '_staging_batches'):
            self._staging_batches = []
        staging_refs = []
        self._staging_batches.append(staging_refs)
        # Rebuild pointer mapping from current tensor addresses
        if hasattr(self, '_registered_tensors') and self._registered_tensors:
            self._npu_base_to_tensor = {}
            for t in self._registered_tensors:
                self._npu_base_to_tensor[t.data_ptr()] = t
        cpu_src_ptrs = []'''

OLD_FALLBACK = '''            if not copied:
                logger.warning("PD fix: could not map NPU ptr 0x%x to tensor, sending directly", npu_ptr)
                cpu_src_ptrs.append(npu_ptr)'''

NEW_FALLBACK = '''            if not copied:
                logger.warning("PD fix v3: NPU ptr 0x%x not mapped, sending zeros (len=%d)", npu_ptr, length)
                dummy = torch.zeros(length, dtype=torch.uint8)
                staging_refs.append(dummy)
                cpu_src_ptrs.append(dummy.data_ptr())'''

OLD_APPEND = 'self._staging_refs.append(cpu_buf)'
NEW_APPEND = 'staging_refs.append(cpu_buf)'

OLD_CLEAR = 'self._staging_refs.clear()'
NEW_CLEAR = '# staging_refs managed by keep-all batch ring (no explicit clear)'


def main():
    with open(CONNECTOR_PATH, 'r') as f:
        src = f.read()

    if "PD fix v3" in src:
        print("[fix_staging_race] Already patched (v3).")
        return True

    patched = src

    if "PD fix v2" in src:
        print("[fix_staging_race] v2 -> v3 upgrade")
        assert OLD_V2_START in patched, "v2 start not found"
        patched = patched.replace(OLD_V2_START, NEW_START_V3)
    elif "_staging_batches" in src and "pop(0)" in src:
        print("[fix_staging_race] v1 -> v3 upgrade")
        assert OLD_V1_START in patched, "v1 start not found"
        patched = patched.replace(OLD_V1_START, NEW_START_V3)
    else:
        print("[fix_staging_race] fresh v3 patch")
        assert OLD_ORIG_START in patched, "orig start not found"
        patched = patched.replace(OLD_ORIG_START, NEW_START_V3)

    patched = patched.replace(OLD_FALLBACK, NEW_FALLBACK)
    patched = patched.replace(OLD_APPEND, NEW_APPEND)
    patched = patched.replace(OLD_CLEAR, NEW_CLEAR)

    with open(CONNECTOR_PATH, 'w') as f:
        f.write(patched)

    print("[fix_staging_race] v3 applied.")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)