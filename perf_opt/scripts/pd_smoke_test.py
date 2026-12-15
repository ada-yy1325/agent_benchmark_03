#!/usr/bin/env python3
"""Quick PD smoke test: launch P+D, send 1 request, measure E2E TTFT.
Checks if PD separation works on current stack.
"""
import os, sys, json, time, subprocess, signal, urllib.request, urllib.error

PROJECT = "/inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test"
MODEL   = f"{PROJECT}/models/DeepSeek-V4-Flash-w8a8-npu16"
TMP     = "/tmp/pd_smoke_test"
LAUNCH  = f"{PROJECT}/perf_opt/scripts/launch_pd_dp.py"

os.makedirs(TMP, exist_ok=True)

def health(port, timeout=5):
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout)
        return r.status == 200
    except Exception:
        return False

def wait_health(port, timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if health(port):
            print(f"  :{port} HEALTHY")
            return True
        remaining = max(0, int(deadline - time.time()))
        if remaining % 30 < 5:
            print(f"  :{port} ... {remaining}s")
        time.sleep(10)
    return False

def send_request(port):
    """Send a single completion request to test PD proxy pattern."""
    import json as _json
    data = _json.dumps({
        "model": "dsv4",
        "prompt": "Hello, explain quantum computing in one paragraph.",
        "max_tokens": 100,
        "temperature": 0,
    }).encode()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=data,
            headers={"Content-Type": "application/json"}
        )
        t0 = time.time()
        resp = urllib.request.urlopen(req, timeout=120)
        body = resp.read().decode()
        dt = time.time() - t0
        result = _json.loads(body)
        text = result.get("choices", [{}])[0].get("text", "")[:100]
        tokens = result.get("usage", {}).get("completion_tokens", 0)
        print(f"  Response: TTFT={dt*1000:.0f}ms, tokens={tokens}, text='{text[:80]}...'")
        return dt, tokens
    except Exception as e:
        print(f"  Request FAILED: {e}")
        return None, None

print("=" * 60)
print("PD SMOKE TEST")
print("=" * 60)

# Kill existing vLLM
subprocess.run(f"python3 {PROJECT}/perf_opt/scripts/_kill_vllm.py", shell=True)
time.sleep(2)

# Launch PD
print("\n[1] Launching PD+MTP spec=1...")
env = os.environ.copy()
env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
p = subprocess.Popen(
    ["python3", LAUNCH, "--spec", "1"],
    stdout=open(f"{TMP}/launcher.log", "w"),
    stderr=subprocess.STDOUT,
    env=env,
)

# Wait for P
print("\n[2] Waiting for Prefill :8000...")
if not wait_health(8000, timeout=900):
    print("FAIL: Prefill did not become healthy")
    p.terminate()
    sys.exit(1)

# Wait for D  
print("\n[3] Waiting for Decode :8001...")
if not wait_health(8001, timeout=900):
    print("FAIL: Decode did not become healthy")
    p.terminate()
    sys.exit(1)

print("\n[4] BOTH HEALTHY! Sending test request via P :8000...")
time.sleep(5)  # Let PD handshake complete

# Test request through P (which should proxy to D)
ttft, tokens = send_request(8000)
if ttft:
    print(f"\n[5] SUCCESS: PD E2E TTFT = {ttft*1000:.0f}ms, tokens = {tokens}")
else:
    print("\n[5] PD request failed - check logs")

# Also try direct D
print("\n[6] Test direct D :8001...")
ttft_d, tokens_d = send_request(8001)
if ttft_d:
    print(f"  Direct D TTFT = {ttft_d*1000:.0f}ms")

# Cleanup
p.send_signal(signal.SIGINT)
time.sleep(3)
subprocess.run(f"python3 {PROJECT}/perf_opt/scripts/_kill_vllm.py", shell=True)
print("\nDone")