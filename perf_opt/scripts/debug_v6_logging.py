#!/usr/bin/env python3
"""Debug: add sys.stderr.write to execute_model to verify it's called."""
import sys
path='/opt/mamba/lib/python3.13/site-packages/vllm/v1/worker/gpu_model_runner.py'
with open(path) as f:
    lines = f.readlines()

# Find _t_em_start line and add a debug print after it
for i, line in enumerate(lines):
    if '_t_em_start = time.perf_counter()  # PD_V6' in line:
        indent = line[:len(line) - len(line.lstrip())]
        debug_line = f"{indent}import sys; sys.stderr.write('PD_V6_ENTER execute_model called!\\n'); sys.stderr.flush()\n"
        lines.insert(i + 1, debug_line)
        print(f"Added debug print at line {i+2}")
        break

# Replace logging.warning blocks with sys.stderr.write  
new_lines = []
skip = 0
for i, l in enumerate(lines):
    if skip > 0:
        skip -= 1
        continue
    if 'logging.warning(' in l and i + 1 < len(lines) and 'PD_V6_TIMING' in lines[i + 1]:
        indent = l[:len(l) - len(l.lstrip())]
        tag = lines[i + 1].strip().strip('"')
        if 'D_model_forward' in tag:
            new_lines.append(f'{indent}sys.stderr.write(f"PD_V6_TIMING D_model_forward dur={{_t_mf_end - _t_mf_start:.6f}}s em_total={{_t_mf_end - _t_em_start:.6f}}s\\n")\n')
        elif 'D_execute_model_total' in tag:
            new_lines.append(f'{indent}sys.stderr.write(f"PD_V6_TIMING D_execute_model_total dur={{_t_em_end - _t_em_start:.6f}}s\\n")\n')
        else:
            new_lines.append(l)
        # Skip the string line + params + closing paren
        j = i + 1
        while j < len(lines):
            if lines[j].strip() == ')':
                skip = j - i
                break
            j += 1
        continue
    new_lines.append(l)

with open(path, 'w') as f:
    f.writelines(new_lines)

with open(path) as f:
    compile(f.read(), 'test', 'exec')
print("Syntax OK, file updated")