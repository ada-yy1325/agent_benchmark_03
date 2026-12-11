#!/usr/bin/env python3
"""Send a command to the shared-disk bridge agent and print the result.

Usage (from ``inspire notebook exec``)
--------------------------------------
    python3 bridge_send.py --bridge-dir /inspire/.../perf_opt/.bridge \\
        'curl -s http://127.0.0.1:8000/health'

    python3 bridge_send.py --bridge-dir /inspire/.../perf_opt/.bridge \\
        --timeout 120 'tmux new-session -d -s vllm "python3 run.py"'
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

DEFAULT_POLL_SEC = 1.0
DEFAULT_TIMEOUT = 300
MAX_WAIT_SEC = 600  # overall maximum wait


def _wait_for_result(
    result_path: Path,
    poll_sec: float,
    max_wait: float,
) -> dict | None:
    deadline = time.time() + max_wait
    while time.time() < deadline:
        if result_path.exists():
            try:
                raw = result_path.read_text(encoding="utf-8")
                return json.loads(raw)
            except (json.JSONDecodeError, OSError):
                pass  # file may be partially written
        time.sleep(poll_sec)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Send a command to the bridge agent via shared disk."    )
    parser.add_argument(
        "command",
        help="Shell command to execute",
    )
    parser.add_argument(
        "--bridge-dir",
        default=os.environ.get("BRIDGE_DIR", ""),
        help="Root directory for bridge IPC",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help=f"Command timeout in seconds (default: {DEFAULT_TIMEOUT})",
    )
    parser.add_argument(
        "--poll-sec",
        type=float,
        default=DEFAULT_POLL_SEC,
        help=f"Poll interval for result (default: {DEFAULT_POLL_SEC})",
    )
    parser.add_argument(
        "--max-wait",
        type=int,
        default=MAX_WAIT_SEC,
        help=f"Maximum wait for result in seconds (default: {MAX_WAIT_SEC})",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Output result as JSON",
    )
    args = parser.parse_args()

    if not args.bridge_dir:
        print("ERROR: --bridge-dir is required", file=sys.stderr)
        sys.exit(2)

    bridge_dir = Path(args.bridge_dir).resolve()
    jobs_dir = bridge_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    job_id = uuid.uuid4().hex[:12]
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    cmd_path = job_dir / "cmd.json"
    result_path = job_dir / "result.json"

    # Write command
    _tmp = cmd_path.with_name("cmd.json.tmp." + uuid.uuid4().hex[:8])
    _tmp.write_text(
        json.dumps({"cmd": args.command, "timeout": args.timeout}, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(_tmp, cmd_path)

    # Wait for result
    result = _wait_for_result(result_path, args.poll_sec, args.max_wait)
    if result is None:
        print("ERROR: Bridge agent did not respond within timeout", file=sys.stderr)
        sys.exit(1)

    rc = result.get("rc", -1)
    stdout = result.get("stdout", "") or ""
    stderr = result.get("stderr", "") or ""

    if args.json_output:
        json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
        sys.exit(0 if rc == 0 else 1)

    if stdout:
        sys.stdout.write(stdout)
        if not stdout.endswith("\n"):
            sys.stdout.write("\n")
    if stderr:
        sys.stderr.write(stderr)
        if not stderr.endswith("\n"):
            sys.stderr.write("\n")
    sys.exit(rc)


if __name__ == "__main__":
    main()