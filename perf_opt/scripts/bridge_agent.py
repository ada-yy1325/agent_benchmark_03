#!/usr/bin/env python3
"""Shared-disk IPC bridge agent.

Run this on the user's **persistent shell** (inside a tmux session or directly
via ``inspire notebook shell``).  It polls a jobs directory on /inspire/ and
executes commands written there by ``bridge_send.py`` (called from ``inspire
notebook exec``).

Protocol
--------
1. Sender creates  ``<BRIDGE_DIR>/jobs/<uuid>/cmd.json``  containing
   ``{"cmd": "<shell command>", "timeout": <seconds>}``.
2. Agent picks up the oldest job without a ``result.json``, executes the
   command, and writes ``result.json``.
3. Sender polls for ``result.json``, reads it, and prints the output.

Usage (user's shell)
--------------------
    python3 bridge_agent.py [--bridge-dir /inspire/.../perf_opt/.bridge]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

DEFAULT_POLL_SEC = 2.0
DEFAULT_TIMEOUT = 300


def _atomic_write(path: Path, payload: str) -> None:
    tmp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex[:8])
    try:
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def find_oldest_job(jobs_dir: Path) -> tuple[Path, Path] | tuple[None, None]:
    """Return (job_dir, cmd_path) of oldest pending job, or (None, None)."""
    if not jobs_dir.exists():
        return None, None
    candidates: list[tuple[float, Path, Path]] = []
    for entry in sorted(jobs_dir.iterdir()):
        if not entry.is_dir():
            continue
        cmd_path = entry / "cmd.json"
        result_path = entry / "result.json"
        if result_path.exists():
            continue  # already done
        if not cmd_path.exists():
            continue
        mtime = cmd_path.stat().st_mtime
        candidates.append((mtime, entry, cmd_path))
    if not candidates:
        return None, None
    candidates.sort(key=lambda t: t[0])
    return candidates[0][1], candidates[0][2]


def execute_job(job_dir: Path, cmd_path: Path) -> None:
    """Execute the command and write result.json."""
    result_path = job_dir / "result.json"
    try:
        payload = json.loads(cmd_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        _atomic_write(
            result_path,
            json.dumps({"rc": -1, "stdout": "", "stderr": "Invalid cmd.json"}, ensure_ascii=False),
        )
        return

    cmd = str(payload.get("cmd", "") or "").strip()
    timeout = max(1, int(payload.get("timeout", DEFAULT_TIMEOUT)))
    if not cmd:
        _atomic_write(
            result_path,
            json.dumps({"rc": -1, "stdout": "", "stderr": "Empty command"}, ensure_ascii=False),
        )
        return

    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        _atomic_write(
            result_path,
            json.dumps(
                {
                    "rc": proc.returncode,
                    "stdout": proc.stdout or "",
                    "stderr": proc.stderr or "",
                },
                ensure_ascii=False,
            ),
        )
    except subprocess.TimeoutExpired:
        _atomic_write(
            result_path,
            json.dumps(
                {
                    "rc": -1,
                    "stdout": "",
                    "stderr": f"Command timed out after {timeout}s",
                },
                ensure_ascii=False,
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared-disk IPC bridge agent")
    parser.add_argument(
        "--bridge-dir",
        default=os.environ.get("BRIDGE_DIR", ""),
        help="Root directory for bridge IPC (default: <ENV BRIDGE_DIR>)",
    )
    parser.add_argument(
        "--poll-sec",
        type=float,
        default=DEFAULT_POLL_SEC,
        help=f"Poll interval in seconds (default: {DEFAULT_POLL_SEC})",
    )
    args = parser.parse_args()

    bridge_dir = Path(args.bridge_dir or "").resolve()
    jobs_dir = bridge_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[bridge_agent] Listening on {jobs_dir}")
    print("[bridge_agent] Write a command with:")
    print(f"  python3 bridge_send.py --bridge-dir {bridge_dir} '<your command>'")
    print("[bridge_agent] Press Ctrl+C to stop.\n")

    def _handle_sig(*_args: object) -> None:
        print("\n[bridge_agent] Shutting down.")
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    while True:
        job_dir, cmd_path = find_oldest_job(jobs_dir)
        if job_dir is None:
            time.sleep(args.poll_sec)
            continue

        print(f"[bridge_agent] Executing job {job_dir.name}...")
        execute_job(job_dir, cmd_path)
        print(f"[bridge_agent] Job {job_dir.name} done.")


if __name__ == "__main__":
    main()