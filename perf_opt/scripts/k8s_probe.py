#!/usr/bin/env python3
"""Probe: check K8s API to find pods, test connectivity."""
import json, os, sys

def read_secret(name):
    base = "/var/run/secrets/kubernetes.io/serviceaccount"
    path = os.path.join(base, name)
    if os.path.exists(path):
        return open(path).read().strip()
    # Try symlink resolution
    real = os.path.join(base, "..data", name)
    if os.path.exists(real):
        return open(real).read().strip()
    return ""

token = read_secret("token")
namespace = read_secret("namespace")
cacrt = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"

print(f"namespace={namespace}")
print(f"token_prefix={token[:20]}...")
print()

# Try to list pods
import subprocess
cmd = [
    "curl", "-s",
    "--cacert", cacrt,
    "-H", f"Authorization: Bearer {token}",
    f"https://10.96.0.1/api/v1/namespaces/{namespace}/pods",
]
result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
if result.returncode != 0:
    print(f"curl failed: {result.stderr}")
    sys.exit(1)

try:
    data = json.loads(result.stdout)
except json.JSONDecodeError as e:
    print(f"JSON parse error: {e}")
    print(f"Raw response (first 500): {result.stdout[:500]}")
    sys.exit(1)

if "items" not in data:
    print(f"K8s API error response:")
    print(json.dumps(data, indent=2)[:500])
    sys.exit(1)

for pod in data["items"]:
    name = pod["metadata"]["name"]
    ip = pod.get("status", {}).get("podIP", "?")
    host_ip = pod.get("status", {}).get("hostIP", "?")
    phase = pod.get("status", {}).get("phase", "?")
    print(f"{name:55s} podIP={ip:15s} hostIP={host_ip:15s} {phase}")