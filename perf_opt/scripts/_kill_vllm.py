#!/usr/bin/env python3
"""Kill all vllm serve processes without killing the bridge."""
import os, signal, subprocess

# Use pgrep to find vllm processes, then kill by PID
out = subprocess.run(['pgrep', '-f', 'vllm serve'], capture_output=True, text=True)
pids = out.stdout.strip().split()
print(f'Found {len(pids)} vllm processes: {pids}')
for pid_str in pids:
    try:
        pid = int(pid_str)
        os.kill(pid, signal.SIGKILL)
        print(f'Killed PID {pid}')
    except Exception as e:
        print(f'PID {pid_str}: {e}')
print('Done')