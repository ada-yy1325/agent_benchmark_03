#!/usr/bin/env python3
"""V6: add timing to gpu_model_runner.py execute_model().

Bridges gap between V5 (Mooncake CPU->NPU copy ~9ms) and proxy PERF_V2S
(S3_Dsetup ~3000ms). Adds PD_V6_TIMING logs for model forward + total em.
"""
import re, sys, os

TARGET = "/opt/mamba/lib/python3.13/site-packages/vllm/v1/worker/gpu_model_runner.py"
if not os.path.exists(TARGET):
    for alt in [
        "/opt/mamba/lib/python3.13/site-packages/vllm/v1/worker/gpu/model_runner.py"
    ]:
        if os.path.exists(alt):
            TARGET = alt
            break
    else:
        for root, _, files in os.walk("/opt/mamba/lib/python3.13/site-packages/vllm"):
            for f in files:
                if f == "gpu_model_runner.py":
                    TARGET = os.path.join(root, f)
                    break
            else:
                continue
            break
        if not os.path.exists(TARGET):
            print("ERROR: gpu_model_runner.py not found")
            sys.exit(1)

print(f"=== V6 Target: {TARGET} ===")
with open(TARGET) as f:
    src = f.read()
patches = 0

# P1: ensure import time
if "import time" not in src:
    last = None
    for m in re.finditer(r'^(import |from )', src, re.MULTILINE):
        last = m
    if last:
        nl = src.find("\n", last.end())
        src = src[:nl+1] + "import time  # PD_V6\n" + src[nl+1:] if nl >= 0 else src[:last.end()] + "\nimport time  # PD_V6\n" + src[last.end():]
    else:
        src = "import time  # PD_V6\n" + src
    patches += 1
    print("P1: added import time")
else:
    patches += 1
    print("P1: import time exists")

# P2: add _t_em_start at execute_model body start
em = re.search(r'def execute_model\s*\([^)]*\)', src)
if em:
    sc = src.find(":", em.start())
    if sc < 0:
        sc = em.end()
    bs = src.find("\n", sc) + 1
    if bs > 0:
        rest = src[bs:bs+600]
        im = re.match(r'(\s*)\S', rest)
        ind = im.group(1) if im else "        "
        actual = bs
        if '"""' in rest[:200]:
            de = src.find('"""', bs + 3)
            if de >= 0:
                actual = src.find("\n", de) + 1
        src = src[:actual] + f"{ind}_t_em_start = time.perf_counter()  # PD_V6\n" + src[actual:]
        patches += 1
        print("P2: entry timing added")
    else:
        print("WARN P2: no body start")
else:
    print("WARN P2: execute_model not found")
# P3: add _t_mf_start BEFORE model/graph call
mpats = [
    r'self\.driver_worker\.model_runner\._model_execute\s*\(',
    r'self\._model_execute\s*\(',
    r'self\.cuda_graph_runner\s*\.\s*run\s*\(',
    r'self\._graph_runner\s*\.\s*run\s*\(',
    r'self\.model\s*\(',
]
found = False
for pat in mpats:
    for m in re.finditer(pat, src):
        if em and m.start() < em.start():
            continue
        ls = src.rfind("\n", 0, m.start()) + 1
        indent = re.match(r'(\s*)', src[ls:m.start()]).group(1)
        src = src[:ls] + f"{indent}_t_mf_start = time.perf_counter()  # PD_V6 mf_start\n" + src[ls:]
        found = True
        patches += 1
        print(f"P3: before model call")
        break
    if found:
        break
if not found:
    print("WARN P3: no model call found")
# P4: add timing AFTER model call
if found:
    mk = "_t_mf_start = time.perf_counter()  # PD_V6 mf_start"
    idx = src.find(mk)
    if idx >= 0:
        ln = src.find("\n", idx)
        if ln >= 0:
            rst = src[ln+1:ln+1+2000]
            cm = re.search(r'(self\.\S+\s*\(|_model_execute\s*\()', rst)
            if cm:
                pp = ln + 1 + cm.start() + len(cm.group(0)) - 1
                depth = 1
                k = pp
                while k < len(src) and depth > 0:
                    if src[k] == '(':
                        depth += 1
                    elif src[k] == ')':
                        depth -= 1
                    k += 1
                while k < len(src) and src[k] in ' \t':
                    k += 1
                ia = k + 1 if (k < len(src) and src[k] == '\n') else k
                cls = src.rfind("\n", 0, pp) + 1
                cim = re.match(r'(\s*)', src[cls:])
                cind = cim.group(1) if cim else "        "
                tc = (
                    f"{cind}_t_mf_end = time.perf_counter()  # PD_V6\n"
                    f"{cind}logger.info(\n"
                    f'{cind}    "PD_V6_TIMING D_model_forward dur=%.6fs em_total=%.6fs",\n'
                    f"{cind}    _t_mf_end - _t_mf_start,\n"
                    f"{cind}    _t_mf_end - _t_em_start,\n"
                    f"{cind})\n"
                )
                src = src[:ia] + tc + src[ia:]
                patches += 1
                print("P4: after model call")
            else:
                print("WARN P4: no call after marker")
# P5: add total timing before last return in execute_model
if em:
    mim = re.search(r'\n(\s*)def execute_model', src)
    mind = mim.group(1) if mim else "    "
    ep = re.compile(r'\n' + re.escape(mind) + r'(?:def |class |@)')
    em_end = ep.search(src, em.end())
    ee = em_end.start() if em_end else len(src)
    rps = []
    for m in re.finditer(r'\n(\s+)return\b', src[em.start():ee]):
        rps.append((em.start() + m.start() + 1, m.group(1)))
    if rps:
        lr, li = rps[-1]
        tc = (
            f"{li}_t_em_end = time.perf_counter()  # PD_V6\n"
            f"{li}logger.info(\n"
            f'{li}    "PD_V6_TIMING D_execute_model_total dur=%.6fs",\n'
            f"{li}    _t_em_end - _t_em_start,\n"
            f"{li})\n"
        )
        src = src[:lr] + "\n" + tc + src[lr:]
        patches += 1
        print("P5: total timing before return")
    else:
        print("WARN P5: no return in execute_model")
else:
    print("WARN P5: skipped (no em)")

# Write back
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