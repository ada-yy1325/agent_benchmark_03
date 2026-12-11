#!/usr/bin/env python3
"""Probe v2: check what K8s API endpoints the service account can access."""
import json, os, subprocess, sys

def read_secret(name):
    base = "/var/run/secrets/kubernetes.io/serviceaccount"
    path = os.path.join(base, name)
    if os.path.exists(path):
        return open(path).read().strip()
    real = os.path.join(base, "..data", name)
    if os.path.exists(real):
        return open(real).read().strip()
    return ""

token = read_secret("token")
namespace = read_secret("namespace")
pod_name = os.environ.get("HOSTNAME", os.environ.get("MY_POD_NAME", ""))
cacrt = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"

if not pod_name:
    print("ERROR: cannot determine pod name")
    sys.exit(1)

def k8s_get(path):
    cmd = ["curl", "-s", "-w", "\n%{http_code}", "--cacert", cacrt,
           "-H", f"Authorization: Bearer {token}",
           f"https://10.96.0.1{path}"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    body, _, code = result.stdout.rpartition("\n")
    try:
        code = int(code.strip())
    except ValueError:
        code = -1
    return code, body

print(f"Pod: {pod_name}")
print(f"Namespace: {namespace}")
print()

# Test: read own pod
print("=== GET /api/v1/.../pods/{pod_name} ===")
code, body = k8s_get(f"/api/v1/namespaces/{namespace}/pods/{pod_name}")
print(f"HTTP {code}")
if code == 200:
    data = json.loads(body)
    print(f"  phase: {data.get('status',{}).get('phase','?')}")
    print(f"  hostIP: {data.get('status',{}).get('hostIP','?')}")
    print(f"  podIP: {data.get('status',{}).get('podIP','?')}")
    # Check containers
    for c in data.get("spec",{}).get("containers",[]):
        print(f"  container: {c['name']}")
else:
    print(body[:300])

# Test: access /api/v1 (API resources)
print()
print("=== GET /api/v1 ===")
code, body = k8s_get("/api/v1")
print(f"HTTP {code}")
if code == 200:
    data = json.loads(body)
    resources = [r["name"] for r in data.get("resources",[]) if "pods" in r["name"]]
    print(f"  pod-related resources: {resources}")
else:
    print(body[:300])

# Test: self subject access review
print()
print("=== SelfSubjectAccessReview: can I exec into pods? ===")
sar = {
    "apiVersion": "authorization.k8s.io/v1",
    "kind": "SelfSubjectAccessReview",
    "spec": {
        "resourceAttributes": {
            "namespace": namespace,
            "verb": "create",
            "resource": "pods",
            "subresource": "exec",
        }
    }
}
sar_json = json.dumps(sar)
cmd = ["curl", "-s", "--cacert", cacrt,
       "-H", f"Authorization: Bearer {token}",
       "-H", "Content-Type: application/json",
       "-X", "POST", "-d", sar_json,
       "https://10.96.0.1/apis/authorization.k8s.io/v1/selfsubjectaccessreviews"]
result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
print(f"Response: {result.stdout[:500]}")