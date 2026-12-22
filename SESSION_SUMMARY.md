# 会话状态摘要 — PD 解耦 TTFT 调试

> 生成时间: 2026-12-22 13:10 CST  
> 给下一个新会话使用。阅读此文件即可恢复上下文继续工作。

## 一、项目背景

**项目**: DeepSeek-V4-Flash-w8a8-npu16 在 910B NPU 上的 PD 解耦性能优化。

核心文件:
- perf_opt/scripts/gen_pd_opt.py — 生成 P/D 启动脚本 + tmux 管理
- perf_opt/scripts/pd_proxy.py — HTTP proxy, 路由 P->D, 内嵌 PERF timing
- perf_opt/scripts/patch_mooncake_v4.py — V4 优化 D 侧 CPU->NPU copy
- perf_opt/scripts/patch_mooncake_v5_timing.py — V5 Mooncake connector 微秒级 timing

## 二、远程环境

实例: quant-test (16 卡, 昇腾卡公共空间)
远程路径: /inspire/sj-ssd3/project/project-public/s26068/agent_benchmark_test
GitHub: https://github.com/ada-yy1325/agent_benchmark_03.git
GPU: ASCEND 910B2C x16, 64 GB HBM each
Python: 3.13, PyTorch 2.11 + torch_npu
远程 git: 落后于本地 (本地 1eceb1a, 远程 5bd0489)

远程操作:
  inspire notebook exec quant-test --workspace 昇腾卡公共空间 '<cmd>'
  inspire notebook metrics quant-test --workspace 昇腾卡公共空间
  inspire notebook shell quant-test --workspace 昇腾卡公共空间
  inspire notebook save-image quant-test --workspace 昇腾卡公共空间  (安装新依赖后)

注意: GitHub 在远程机器上连不上 (443 超时)

## 三、当前远程运行状态

P (Prefill): 运行中, port=8000, tmux=pd_prefill_0, NPU 0-7, TP=8
D (Decode): 运行中, port=8100, tmux=pd_decode_0, NPU 8-15, TP=8
Proxy: 未运行, port=8002

关键配置: MTP ON (spec=1, enforce_eager=true), cudagraph_mode=FULL_DECODE_ONLY
D 启动时执行 CUDA graph capture (24 decode shapes)

Proxy 启动命令:
  tmux new-session -d -s pd_proxy 'python3 perf_opt/scripts/pd_proxy.py --serial --prefill-url http://127.0.0.1:8000 --decode-url http://127.0.0.1:8100 2>&1 | tee /tmp/pd_proxy_v2s.log'

## 四、核心调试数据

### 耗时模型 (proxy serial)
  Client -> Proxy -> P(prefill) -> Proxy -> D(decode) -> Proxy -> Client
  |____S1_prefill____|              |_______S3_Dsetup________|

S1_prefill: P prefill 耗时
S3_Dsetup: D 从收请求到第一个 token (含 KV transfer + model forward)

### MTP ON 基准 (spec=1)
  短 prompt 12t:   S1=0.18s S3=0.80s Total=0.98s
  长 prompt 1505t: S1=0.20s S3=3.08s Total=3.28s

### MTP OFF 数据
  短 prompt:     S1=0.21s S3=0.79s Total=1.00s
  长 prompt:     S1=0.33s S3=4.78s Total=5.11s
  长+enforce_eager: S1=0.36s S3=15.82s Total=16.18s (极慢!)

### V5 Timing (D 侧 Mooncake)
  D_update_state_after_alloc: ~0.000025s
  D_CPU_NPU_copy (15 blocks): ~0.009s (V4 优化生效! 从 768ms -> 9ms)

关键: 9ms KV copy, 但 S3_Dsetup = 3000ms. 多出 2990ms 在模型 forward 或 graph capture.
Timing 在此处断裂 — 没有模型 forward 的 instrumentation.

## 五、关键发现

1. 主瓶颈: NPU CUDA Graph Capture
   短 prompt S3=0.80s vs 长 prompt S3=3.08s, 差 2.28s.
   新 prompt shape 不匹配已捕获的 24 graphs -> 首次请求触发新的 capture.
   enforce_eager 在 --speculative-config 中只影响 MTP, 不影响基础模型.
   独立 --enforce-eager 在 NPU 上极慢 (15.8s), 不可行.

2. MTP 不是主因: ON=0.80s vs OFF=0.79s (短 prompt 几乎相同).
   OFF 长 prompt=4.78s vs ON=3.08s, 差 1.7s 来源待查.

3. V4 优化成功: KV transfer CPU->NPU copy 768ms -> 9ms.

4. V5 Timing 覆盖不全: 缺模型 forward 的 timing.

## 六、下一步 (优先级排序)

P0: 加 V6 timing 到 gpu_model_runner.py 的 execute_model(), 定位 3000ms 组成.
P1: Pre-warmup 多个 prompt 长度预热所有 graph shapes.
P2: 深度对比 MTP ON/OFF 的 graph capture log, 确认 graph keys 差异.
P3: Pipeline KV transfer + Forward (streaming load).

## 七、常用命令 Cheatsheet

# 重启 P/D (MTP ON)
python3 perf_opt/scripts/gen_pd_opt.py --down
python3 perf_opt/scripts/gen_pd_opt.py --spec 1 --start --stagger

# 重启 P/D (MTP OFF)
python3 perf_opt/scripts/gen_pd_opt.py --mtp-off --start --stagger

# 快速测试短 prompt + 查看 timing
grep PERF_V2S /tmp/pd_proxy_v2s.log | tail -3

# 查看 V5 timing / graph capture
grep V5_TIMING /tmp/pd_tmux/decode_0.log | tail -20
grep "Capturing CUDA" /tmp/pd_tmux/decode_0.log | tail -5

# 应用 V4/V5 patches
python3 perf_opt/scripts/patch_mooncake_v4.py
python3 perf_opt/scripts/patch_mooncake_v5_timing.py

## 八、重要注意事项

1. 不要用 nohup + inspire notebook exec 启动长期服务, 用 tmux new-session -d
2. enforce_eager 在 --speculative-config 中只影响 MTP, 不代表基础模型 eager
3. prompt_len 在 proxy PERF 显示为 0 (chat API 用 messages 字段而非 prompt 字段)
4. 安装新依赖后保存镜像: inspire notebook save-image quant-test --workspace 昇腾卡公共空间
5. vLLM-Ascend 自动检测 NPU, 不要加 --device npu

## 九、历史关键 commit

1eceb1a add 4K benchmark script
5bd0489 fix: add --enforce-eager when MTP is off
ac4d211 fix: update gen_pd_opt argparse defaults + support --mtp-off
2b003ca perf: add V5 microsecond timing patch
a2eb276 perf: V4 optimize Mooncake CPU->NPU copy
