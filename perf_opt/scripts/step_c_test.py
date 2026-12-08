#!/usr/bin/env python3
"""Step C: Quick standalone DSV4 test using original October method (start_server_phase5.py)."""
import subprocess, sys
cmd = ["bash", "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test/perf_opt/scripts/svc_ctl.sh", "up_single"]
print(f"[step_c] Running: {' '.join(cmd)}", flush=True)
r = subprocess.run(cmd, timeout=900)
sys.exit(r.returncode)
