#!/usr/bin/env python3
"""Quick access to bridge agent — find, start, test, and send commands.

Usage (from local Mac)
----------------------
    # One-time: start the bridge agent on the remote (user's shell)
    # Run this on the remote AFTER ``inspire notebook shell``:
    #   tmux new-session -d -s bridge \\
    #     'cd /inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test && python3 perf_opt/scripts/bridge_agent.py --bridge-dir perf_opt/.bridge'

    # Then use exec (auto-routed through bridge):
    inspire notebook exec quant-test --workspace 昇腾卡公共空间 \\
      "cd /inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test && \\
       python3 perf_opt/scripts/host_cmd.py 'curl -s http://127.0.0.1:8000/health'"

    # Or with timeout:
    inspire notebook exec quant-test --workspace 昇腾卡公共空间 \\
      "cd /inspire/... && python3 perf_opt/scripts/host_cmd.py --timeout 120 'echo hello'"

This script is a thin wrapper around ``bridge_send.py`` that handles path setup.
"""

from __future__ import annotations

import os
import subprocess
import sys

_BRIDGE_DIR_ENV = "HOST_CMD_BRIDGE_DIR"
_BRIDGE_SEND = os.path.join(os.path.dirname(__file__), "bridge_send.py")


def _default_bridge_dir() -> str:
    """Try to find the bridge directory from environment or convention."""
    env = os.environ.get(_BRIDGE_DIR_ENV, "")
    if env:
        return env
    # Convention: bridge dir is relative to the repo root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    bridge_dir = os.path.join(script_dir, "..", ".bridge")
    return os.path.abspath(bridge_dir)


def main() -> None:
    # We just forward everything to bridge_send.py with the bridge dir
    bridge_dir = _default_bridge_dir()
    args = [
        sys.executable,
        _BRIDGE_SEND,
        "--bridge-dir",
        bridge_dir,
    ]
    # Inject bridge-dir before user args, skip if user already provides --bridge-dir
    user_args = sys.argv[1:]
    if "--bridge-dir" not in user_args:
        args.extend(user_args)
    else:
        args = [sys.executable, _BRIDGE_SEND] + user_args

    sys.exit(subprocess.call(args))


if __name__ == "__main__":
    main()