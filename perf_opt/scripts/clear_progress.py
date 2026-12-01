#!/usr/bin/env python3
"""Clear SLO benchmark progress for re-running."""
import json, sys
PROGRESS = "pd_deployment/results/slo_scan/progress.json"
key = sys.argv[1] if len(sys.argv) > 1 else "pd_mtp/4k1k"
with open(PROGRESS) as f:
    p = json.load(f)
if key in p:
    del p[key]
    with open(PROGRESS, "w") as f:
        json.dump(p, f, indent=2)
    print(f"Cleared: {key}")
else:
    print(f"Not found: {key}")