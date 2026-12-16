#!/usr/bin/env python3
"""Fix P-side CPU staging: clear _staging_refs after each send, add INFO log."""
import shutil

C = "/opt/mamba/lib/python3.13/site-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"
shutil.copy2(C, C + ".bak_staging_fix_clear")

with open(C) as f:
    src = f.read()

old = """        duration = time.perf_counter() - start_time
        if ret_value == 0:
            self.xfer_stats.record_transfer(
                duration_s=duration,
                total_bytes=sum(lengths),
                num_descs=len(src_ptrs),
            )
            logger.debug(\"Sending to %s done, took %s\", remote_session, duration)
        else:
            self.xfer_stats.record_failed_transfer()
            logger.warning(
                \"Sending to %s failed (ret=%s) after %s (%d descriptors, %d bytes)\",
                remote_session,"""

new = """        duration = time.perf_counter() - start_time
        self._staging_refs.clear()
        if ret_value == 0:
            self.xfer_stats.record_transfer(
                duration_s=duration,
                total_bytes=sum(lengths),
                num_descs=len(src_ptrs),
            )
            logger.info(\"PD fix P-side: send done to %s, %.3fs, %d bytes\",
                       remote_session, duration, sum(lengths))
        else:
            self.xfer_stats.record_failed_transfer()
            logger.warning(
                \"Sending to %s failed (ret=%s) after %s (%d descriptors, %d bytes)\",
                remote_session,"""

assert old in src, "old text not found"
src = src.replace(old, new, 1)

with open(C, "w") as f:
    f.write(src)

print("✓ P-side staging fix applied: clear _staging_refs + INFO log")