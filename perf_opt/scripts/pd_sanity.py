#!/usr/bin/env python3
"""Quick PD sanity check: metrics + single request."""
import urllib.request as ur, json, time

def get_metrics(port):
    try:
        r = ur.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5)
        text = r.read().decode()
        for line in text.split("\n"):
            if any(k in line for k in ["kv_transfer", "prompt_tokens_by_source", "external_kv"]):
                if not line.startswith("#"):
                    print(f"  :{port} {line.strip()}")
    except Exception as e:
        print(f"  :{port} error: {e}")

def send_test(port):
    data = json.dumps({"model": "dsv4", "prompt": "解释一下量子计算", "max_tokens": 100, "temperature": 0}).encode()
    try:
        t0 = time.time()
        r = ur.urlopen(ur.Request(f"http://127.0.0.1:{port}/v1/completions", data=data, headers={"Content-Type": "application/json"}), timeout=120)
        dt = time.time() - t0
        result = json.loads(r.read())
        ttft = dt * 1000
        tokens = result.get("usage", {}).get("completion_tokens", 0)
        text = result.get("choices", [{}])[0].get("text", "")[:80].replace("\n", " ")
        print(f"  :{port} TTFT={ttft:.0f}ms tokens={tokens} text='{text}...'")
        return ttft, tokens
    except Exception as e:
        print(f"  :{port} FAIL: {e}")
        return None, None

print("=" * 60)
print("PD SANITY CHECK")
print("=" * 60)

# Health
for port in [8000, 8001]:
    try:
        r = ur.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)
        print(f"  :{port} Health: {r.status}")
    except Exception as e:
        print(f"  :{port} Health: DOWN ({e})")

# Metrics
print("\n--- Metrics (before request) ---")
for port in [8000, 8001]:
    get_metrics(port)

# Test request via P (which should proxy to D)
print("\n--- Test via P :8000 ---")
send_test(8000)

# Test request direct to D
print("\n--- Test direct to D :8001 ---")
send_test(8001)

# Metrics after
print("\n--- Metrics (after request) ---")
for port in [8000, 8001]:
    get_metrics(port)

print("\nDone")