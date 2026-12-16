#!/usr/bin/env python3
"""Fix staging buffer race condition in P-side _send_blocks.

Problem: self._staging_refs = [] at the top of _send_blocks discards
the previous transfer's staging buffer references. If Mooncake's internal
async I/O hasn't completed yet, the CPU pinned buffers get garbage-collected,
causing "Bad address" errors in tcp_transport_session_impl.h.

Fix: use a ring buffer (self._staging_batches) to keep the last 3 batches
of staging buffers alive, giving Mooncake enough time to complete async I/O.
"""

import sys

CONNECTOR_PATH = "/opt/mamba/lib/python3.13/site-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"

# Old code block to replace
OLD_SEND_START = """import torch
        self._staging_refs = []
        cpu_src_ptrs = []"""

# New code block (ring buffer pattern)
NEW_SEND_START = """import torch
        # PD fix: ring buffer to prevent staging buffer race with async Mooncake I/O.
        # Keep last 3 batches alive so Mooncake's internal TCP threads can finish.
        if not hasattr(self, '_staging_batches'):
            self._staging_batches = []
        staging_refs = []
        self._staging_batches.append(staging_refs)
        if len(self._staging_batches) > 3:
            self._staging_batches.pop(0)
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

    # Check if already patched
    if "_staging_batches" in src:
        print("[fix_staging_race] Already patched (ring buffer found).")
        return True

    # Apply patches
    patched = src

    # 1. Replace __init__ pattern
    assert OLD_SEND_START in patched, "OLD_SEND_START not found — wrong file or already modified"
    patched = patched.replace(OLD_SEND_START, NEW_SEND_START)
    print("[fix_staging_race] 1/3 Replaced staging_refs init with ring buffer.")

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

    print("[fix_staging_race] Patch applied successfully.")
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)