#!/usr/bin/env python3
"""V6 v2: add timing to gpu_model_runner.py execute_model().

Bridges gap between V5 (Mooncake CPU->NPU copy ~9ms) and proxy PERF_V2S
(S3_Dsetup ~3000ms). Adds PD_V6_TIMING logs for model forward + total em.

v2 fixes:
  - P2: insert at function BODY start, not inside signature
  - P3/P4: match self._model_forward() inside execute_model
  - P5: insert before last code block, not inside returns
"""
import re, sys, os

TARGET = "/opt/mamba/lib/python3.13/site-packages/vllm/v1/worker/gpu_model_runner.py"
if not os.path.exists(TARGET):
    for root, _, files in os.walk("/opt/mamba/lib/python3.13/site-packages/vllm"):
        for f in files:
            if f == "gpu_model_runner.py":
                TARGET = os.path.join(root, f)
                break
    if not os.path.exists(TARGET):
        print("ERROR: gpu_model_runner.py not found")
        sys.exit(1)

print(f"=== V6 Target: {TARGET} ===")
with open(TARGET) as f:
    src = f.read()
patches = 0

# ═══ P1: ensure import time ═══
if "import time" not in src:
    last = None
    for m in re.finditer(r'^(import |from )', src, re.MULTILINE):
        last = m
    if last:
        nl = src.find("\n", last.end())
        if nl >= 0:
            src = src[:nl+1] + "import time  # PD_V6\n" + src[nl+1:]
        else:
            src = src[:last.end()] + "\nimport time  # PD_V6\n" + src[last.end():]
    else:
        src = "import time  # PD_V6\n" + src
    patches += 1
    print("P1: added import time")
else:
    patches += 1
    print("P1: import time exists")

# ═══ P2: find execute_model function + insert entry timing ═══
em_match = re.search(r'def execute_model\s*\(.*?\)\s*->\s*[^:]+:', src, re.DOTALL)
if not em_match:
    em_match = re.search(r'def execute_model\s*\(.*?\)\s*:', src, re.DOTALL)
if not em_match:
    print("ERROR: execute_model not found")
    sys.exit(1)
em_sig_start = em_match.start()
em_body_start = src.find("\n", em_match.end()) + 1
rest = src[em_body_start:em_body_start+200]
im = re.match(r'(\s*)\S', rest)
body_indent = im.group(1) if im else "        "
src = src[:em_body_start] + f"{body_indent}_t_em_start = time.perf_counter()  # PD_V6\n" + src[em_body_start:]
patches += 1
print("P2: entry timing at body start")

# Find execute_model end (next method at same indent)
mim2 = re.search(r'\n(\s*)def execute_model', src)
m_indent = mim2.group(1) if mim2 else "    "
ep = re.compile(r'\n' + re.escape(m_indent) + r'(?:def |class |@)')
em_end_m = ep.search(src, em_sig_start + 10)
em_end = em_end_m.start() if em_end_m else len(src)
print(f"P2: execute_model range: {em_sig_start}-{em_end}")
# ═══ P3: add _t_mf_start BEFORE self._model_forward (inside execute_model) ═══
model_pats = [
    r'self\._model_forward\s*\(',        # vLLM v1 primary
    r'self\._model_execute\s*\(',        # fallback
    r'self\.model\s*\(',                 # last resort
]
found_model = False
for pat in model_pats:
    for m in re.finditer(pat, src):
        if em_sig_start <= m.start() <= em_end:
            ls = src.rfind("\n", 0, m.start()) + 1
            indent = re.match(r'(\s*)', src[ls:m.start()]).group(1)
            timing = f"{indent}_t_mf_start = time.perf_counter()  # PD_V6 mf_start\n"
            src = src[:ls] + timing + src[ls:]
            found_model = True
            patches += 1
            print(f"P3: before {pat[:25]}...")
            break
    if found_model:
        break
if not found_model:
    print("WARN P3: no model forward in execute_model")

# ═══ P4: add timing AFTER model_output = self._model_forward(...) ═══
if found_model:
    mk = "_t_mf_start = time.perf_counter()  # PD_V6 mf_start"
    idx = src.find(mk)
    if idx >= 0:
        # Find model_output = self._model_forward(...)
        after = src[idx:idx+3000]
        mf = re.search(r'model_output\s*=\s*self\._model_forward\s*\(', after)
        if not mf:
            mf = re.search(r'model_output\s*=\s*self\._model_execute\s*\(', after)
        if not mf:
            mf = re.search(r'=\s*self\.model\s*\(', after)
        if mf:
            cs = idx + mf.start() + len(mf.group(0)) - 1
            depth, k = 1, cs + 1
            while k < len(src) and depth > 0:
                if src[k] == '(': depth += 1
                elif src[k] == ')': depth -= 1
                k += 1
            while k < len(src) and src[k] in ' \t': k += 1
            if k < len(src) and src[k] == '\n': k += 1
            cl = src.rfind("\n", 0, cs) + 1
            cn = re.match(r'(\s*)', src[cl:]).group(1)
            tc = (
                f"{cn}_t_mf_end = time.perf_counter()  # PD_V6\n"
                f"{cn}logger.info(\n"
                f'{cn}    "PD_V6_TIMING D_model_forward dur=%.6fs em_total=%.6fs",\n'
                f"{cn}    _t_mf_end - _t_mf_start,\n"
                f"{cn}    _t_mf_end - _t_em_start,\n"
                f"{cn})\n"
            )
            src = src[:k] + tc + src[k:]
            patches += 1
            print("P4: after model forward")
        else:
            print("WARN P4: no model_output assign found")
    else:
        print("WARN P4: marker not found")

# ═══ P5: add total timing at execute_model end ═══
ms = "self.execute_model_state = ExecuteModelState("
sp = src.find(ms, em_sig_start, em_end)
if sp >= 0:
    cl = src.rfind("\n", 0, sp) + 1
    cn = re.match(r'(\s*)', src[cl:]).group(1)
    tc = (
        f"{cn}_t_em_end = time.perf_counter()  # PD_V6\n"
        f"{cn}logger.info(\n"
        f'{cn}    "PD_V6_TIMING D_execute_model_total dur=%.6fs",\n'
        f"{cn}    _t_em_end - _t_em_start,\n"
        f"{cn})\n"
    )
    src = src[:cl] + tc + src[cl:]
    patches += 1
    print("P5: total timing at execute_model end")
else:
    print("WARN P5: execute_model_state not found")

# ═══ Write back ═══
if patches >= 3:
    with open(TARGET, "w") as f:
        f.write(src)
    print(f"\n{'='*50}")
    print(f"V6 OK: {patches} patches applied")
    print(f"Tags: PD_V6_TIMING")
    print(f"  D_model_forward / D_execute_model_total")
    print(f"{'='*50}")
else:
    print(f"\nFAIL: only {patches} patches (need >=3). File unchanged.")
    sys.exit(1)