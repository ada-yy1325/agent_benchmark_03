#!/usr/bin/env python3
"""Test PD routing through proxy (:8002)."""
import urllib.request as ur, json, time, sys
port = sys.argv[1] if len(sys.argv) > 1 else "8002"
print(f"=== Test via :{port} ===")
data = json.dumps({"model":"dsv4","prompt":"Python是什么？请用中文简短回答。","max_tokens":50,"temperature":0}).encode()
t0 = time.time()
req = ur.Request(f"http://127.0.0.1:{port}/v1/completions", data=data, headers={"Content-Type":"application/json"})
try:
    r = ur.urlopen(req, timeout=120)
    dt = time.time() - t0
    result = json.loads(r.read())
    usage = result.get("usage", {})
    text = (result.get("choices", [{}])[0].get("text", "") or "")[:200]
    tokens = usage.get("completion_tokens", 0)
    prompt_tokens = usage.get("prompt_tokens", 0)
    print(f"TTFT={dt*1000:.0f}ms prompt_tok={prompt_tokens} completion_tok={tokens}")
    print(f"Text: {text}")
except Exception as e:
    print(f"FAIL: {e}")
    dt = -1

print()
# Check metrics
for port in ["8000", "8001"]:
    print(f"--- :{port} external_kv metrics ---")
    try:
        r = ur.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5)
        text = r.read().decode()
        for line in text.split("\n"):
            if "external_kv_transfer" in line and not line.startswith("#") and "created" not in line:
                print(f"  {line.strip()}")
    except Exception as e:
        print(f"  error: {e}")

print()
# Proxy log
print("--- Proxy log tail ---")
try:
    with open("/tmp/pd_proxy.log") as f:
        lines = f.readlines()
    for line in lines[-10:]:
        print(f"  {line.rstrip()}")
except Exception as e:
    print(f"  error: {e}")