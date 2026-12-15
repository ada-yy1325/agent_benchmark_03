#!/usr/bin/env python3
"""Kill all vllm serve processes without killing the bridge.

Usage:
    python3 _kill_vllm.py          # standalone
    from _kill_vllm import kill_vllm; kill_vllm()  # importable

IRON LAW: NEVER use pkill/pgrep with 'vllm' in inspire notebook exec commands.
The bridge process (host_cmd.py) contains the full remote command string in its
argv -- any substring match on 'vllm' will kill the bridge and disconnect the CLI.
Use this module instead for safe cleanup.
"""
import os, signal, subprocess


def kill_vllm(dry_run=False):
    """Find and kill all vllm serve processes by PID (safe for bridge).
    
    Uses pgrep on target machine, not in the bridge's command context.
    pgrep only matches actual vllm serve processes, not the bridge.
    """
    try:
        out = subprocess.run(
            ['pgrep', '-f', 'vllm serve'],
            capture_output=True, text=True, timeout=10
        )
    except subprocess.TimeoutExpired:
        print('[kill_vllm] pgrep timeout (no vllm processes?)')
        return

    pids = out.stdout.strip().split()
    if not pids:
        print('[kill_vllm] No vllm serve processes found')
        return

    print(f'[kill_vllm] Found {len(pids)} vllm processes: {pids}')
    for pid_str in pids:
        try:
            pid = int(pid_str)
            if dry_run:
                print(f'[kill_vllm] (dry-run) Would kill PID {pid}')
            else:
                os.kill(pid, signal.SIGKILL)
                print(f'[kill_vllm] Killed PID {pid}')
        except ProcessLookupError:
            print(f'[kill_vllm] PID {pid_str} already gone')
        except Exception as e:
            print(f'[kill_vllm] PID {pid_str}: {e}')


def kill_vllm_workers():
    """Kill vLLM worker subprocesses (VLLM::EngineCore, VLLM::Worker).
    
    These are multiprocessing subprocesses with setproctitle names.
    They may not be caught by 'vllm serve' pgrep, but pkill -f 'VLLM::'
    is safe because the bridge's argv is lowercase Python paths.
    """
    subprocess.run(
        ['pkill', '-9', '-f', 'VLLM::'],
        capture_output=True, timeout=10
    )
    print('[kill_vllm_workers] Sent SIGKILL to VLLM:: workers')


# CLI entry point
if __name__ == '__main__':
    kill_vllm()
    kill_vllm_workers()
    print('Done')