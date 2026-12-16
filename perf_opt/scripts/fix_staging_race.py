#!/usr/bin/env python3
"""Fix staging buffer race condition in P-side _send_blocks (v2: keep all).

Problem: self._staging_refs = [] at the top of _send_blocks discards
the previous transfer's staging buffer references. batch_transfer_sync_write
claims to be synchronous but Mooncake's TCP transport reads data
asynchronously after the function returns → "Bad address" in
tcp_transport_session_impl.h → KV pull failures.

v1 (ring buffer=3): Failed — 2352 Bad address errors under c=1 benchmark.
v2 (keep all): Never pop staging batches. Each send leaks ~512KB per TP
  worker, but 100 reqs * 8 TP * 512KB ≈ 400MB total — acceptable for benchmark.
"""

import sys

CONNECTOR_PATH = "/opt/mamba/lib/python3.13/site-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"

# Old code block to replace
OLD_SEND_START = """import torch
        self._staging_refs = []
        cpu_src_ptrs = []"""

# New code block (keep all — no pop)
NEW_SEND_START = """import torch
        # PD fix v2: keep ALL staging batches alive to prevent async Mooncake
        # TCP I/O from accessing freed CPU pinned buffers. batch_transfer_sync_write
        # is NOT truly synchronous — TCP send continues after the function returns.
        # Memory cost: ~512KB per send per TP worker. Acceptable for benchmarks.
        if not hasattr(self, '_staging_batches'):
            self._staging_batches = []
        staging_refs = []
        self._staging_batches.append(staging_refs)
        cpu_src_ptrs = []"""

# Replace self._staging_refs references inside the for loop
OLD_APPEND = "self._staging_refs.append(cpu_buf)"
NEW_APPEND = "staging_refs.append(cpu_buf)"

# Remove self._staging_refs.clear() — ring buffer handles lifecycle
OLD_CLEAR = "self._staging_refs.clear()"
NEW_CLEAR = "# staging refs managed by ring buffer — no explicit clear needed"


def main():
    with open(CONNECTOR_PATH, 'r') as f:
        src = f.read()

    # Check if already v2 patched
    if "PD fix v2" in src:
        print("[fix_staging_race] Already patched (v2 keep-all found).")
        return True

    # Check if v1 patched (ring buffer with pop) — need to re-patch
    if "_staging_batches" in src and "pop(0)" in src:
        print("[fix_staging_race] Detected v1 patch (ring buffer=3), upgrading to v2 (keep all)...")
        # Replace the v1 init block
        OLD_V1 = """import torch
        # PD fix: ring buffer to prevent staging buffer race with async Mooncake I/O.
        # Keep last 3 batches alive so Mooncake's internal TCP threads can finish.
        if not hasattr(self, '_staging_batches'):
            self._staging_batches = []
        staging_refs = []
        self._staging_batches.append(staging_refs)
        if len(self._staging_batches) > 3:
            self._staging_batches.pop(0)
        cpu_src_ptrs = []"""
        NEW_V2 = """import torch
        # PD fix v2: keep ALL staging batches alive to prevent async Mooncake
        # TCP I/O from accessing freed CPU pinned buffers. batch_transfer_sync_write
        # is NOT truly synchronous — TCP send continues after the function returns.
        # Memory cost: ~512KB per send per TP worker. Acceptable for benchmarks.
        if not hasattr(self, '_staging_batches'):
            self._staging_batches = []
        staging_refs = []
        self._staging_batches.append(staging_refs)
        cpu_src_ptrs = []"""
        assert OLD_V1 in src, "v1 init block not found"
        patched = src.replace(OLD_V1, NEW_V2)
        print("[fix_staging_race] v1→v2 upgrade applied successfully.")
        with open(CONNECTOR_PATH, 'w') as f:
            f.write(patched)
        return True

    # Fresh patch (no prior staging fix)
    patched = src

    # 1. Replace _send_blocks init pattern
    assert OLD_SEND_START in patched, "OLD_SEND_START not found — wrong file or already modified"
    patched = patched.replace(OLD_SEND_START, NEW_SEND_START)
    print("[fix_staging_race] 1/3 Replaced staging_refs init with keep-all ring buffer.")

    # 2. Replace append
    count_old = patched.count(OLD_APPEND)
    assert count_old > 0, "OLD_APPEND not found"
    patched = patched.replace(OLD_APPEND, NEW_APPEND)
    print(f"[fix_staging_race] 2/3 Replaced {count_old} x _staging_refs.append → staging_refs.append")

    # 3. Replace clear
    assert OLD_CLEAR in patched, "OLD_CLEAR not found"
    patched = patched.replace(OLD_CLEAR, NEW_CLEAR)
    print("[fix_staging_race] 3/3 Replaced _staging_refs.clear() with ring buffer comment.")

    with open(CONNECTOR_PATH, 'w') as f:
        f.write(patched)

    print("[fix_staging_race] Patch v2 applied successfully.")
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)