#!/bin/bash
# Remote restart script: apply fix + start PD + bench
set -e
ROOT=/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test
cd $ROOT

# Git update
git fetch origin && git reset --hard origin/main

# Apply staging leak fix
python3 perf_opt/scripts/fix_staging_leak.py

# Verify
echo "=== PATCH VERIFY ==="
grep -c '_staging_refs.clear()' /opt/mamba/lib/python3.13/site-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py
echo "=== DONE ==="