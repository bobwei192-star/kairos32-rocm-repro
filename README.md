# Kairos 3.2 ROCm 独立复现（gfx1151）

这个仓库做一件事：把官方权重 `Kairos3.2-WAM-14B-Generalist` 用独立 PyTorch/HIP 实现在 AMD Radeon 8060S（gfx1151）上跑通，并给出每个数字的来源和复现命令。你读完能知道：模型怎么跑起来的、每个性能数字在什么条件下测的、哪些结论有官方依据、哪些只是我们的实现选择。

**2026-12-12 更新**：官方 3.2 完整推理/训练代码已公开（[kairos-agi/kairos32](https://github.com/kairos-agi/kairos32)）。模型卡写的 `kairos-model` 仓库 404 是链接笔误（[Issue #65](https://github.com/kairos-agi/kairos-sensenova/issues/65) 记录）。我们已把独立实现与官方 3.2 源码逐条对拍，**13 项推理契约全部一致或语义等价**（scheduler、GDN、RoPE、文本 97-token、VAE38 选型、Head、unpatchify、联合循环、CFG、history 重钉、flex 路线），详见 [results/official_contract_comparison.md](results/official_contract_comparison.md)。

当前结果一句话：**bf16、5 步去噪下，9 帧小分辨率从 10.671s 优化到 3.015s（3.54×），官方 demo 规模（480×832、21 latent 帧、8190 token）单周期 39.17s；按官方部署语义（SimpleWAM + mutual co-denoise + 物理 FPS RoPE）跑通 LIBERO 闭环，libero_spatial 5 任务从旧语义 0/5 → 5/5 全成功，全量 4 suite 批测 spatial 20/20、object 20/20、goal 15/20、libero_10 1/10（HD 渲染不改变成功率）**，全程输出 finite，峰值显存 21.88GB / 62GB。

## 环境与组件

- GPU：AMD Radeon 8060S（`gfx1151`），ROCm 10.2 PyTorch 2.14，虚拟环境 `/home/aaa/alpamayo2-edge-rocm-repro/venv-rocm10`。
- 权重（全部 ModelScope 官方源，逐文件 SHA-256 对拍通过）：
  - `Kairos3.2-WAM-14B-Generalist/model.safetensors`：21,614,051,064 B，SHA `652396a8…01d8`；
  - `Qwen/Qwen3.5-9B` 四分片（文本编码器，官方契约：chat template → 最后一层 hidden states → 丢弃前 97 个模板 token）；
  - `Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth`：2,818,839,170 B（选 VAE38 的依据 = 3.2 checkpoint `in_dim=48` + Wan2.2 VAE 官方仓库）。
- 性能依赖：`flash-linear-attention==0.6.1`（官方同源 Triton kernel——上游直接 vendored 同一套算子于 `kairos/third_party/fla/`）；torch 自带 `flex_attention`。

## 复现命令

```bash
# 结构对拍（1,965 张量零 missing/unexpected/shape mismatch）
PYTHONPATH=src venv-rocm10/bin/python scripts/check_checkpoint.py results/checkpoint_header.json

# 单元测试（8 项，含 FLA kernel 数值对拍、官方 scheduler 数值手算复核、CFG 契约）
PYTHONPATH=src venv-rocm10/bin/python tests/test_primitives.py

# GPU 基准（真实权重；形状契约写进 JSON）
PYTHONPATH=src venv-rocm10/bin/python scripts/bench_gpu.py --checkpoint checkpoints/Kairos3.2-WAM-14B-Generalist/model.safetensors \
  --output results/gpu_bench_bf16.json --dtype bfloat16 --latent-h 16 --latent-w 28 --history-frames 1 --future-frames 1 --steps 5 --repeats 3

# 热点剖析 / 全组件端到端 / flex A-B 对拍
PYTHONPATH=src venv-rocm10/bin/python scripts/profile_step.py
PYTHONPATH=src venv-rocm10/bin/python scripts/e2e_real.py
PYTHONPATH=src venv-rocm10/bin/python scripts/ab_flex_vs_sdpa.py
```

## 实现与官方契约对照

| 我们的实现 | 官方依据（文件:行为上游仓库内路径） |
|---|---|
| 联合逐步去噪循环：每步 1 次 VideoDiT 前向（history token t=0 / future token t=当步）+ 1 次 joint ActionDiT（消费当步 video K/V），每步后 history 重钉 | `kairos/pipelines/kairos_embodied_wam_pipeline.py:323-450`（`infer_video_action_joint`）、`kairos/modules/dits/mot.py:1188` |
| 部署循环（`predict_action_deploy`）：单次视频 prefill（清洁 history t=0 + 纯噪声 future 于全噪端点，K/V 缓存一次）+ 5 步 [UAS-256 \| latent-32] mutual co-denoise + UAS 输入 mask 每步重置 + 噪声合同（每张量独立 CPU fp32 generator，co 用 seed+1） | `kairos/pipelines/diffsynth/_impl/pipelines/aceworld_video_3_1_pre_wam.py`（`infer_action`）、`multi_dit_wrapper.py`（`mot_infer_pure_action_dit_once_with_video_cache`、`mot_pre_video_dit`/`mot_pre_action_dit`） |
| 物理 FPS RoPE：video 位置 `arange(f)*base_fps/fps`（LIBERO bucket fps=20/3）、UAS 段 `(arange(H)+1)*base_fps/4/action_fps`、latent 段同构（`co_latent_fps`），角度基复用 video 时间轴 cache 第 1 行 | `multi_dit_wrapper.py:884-971`（fps 路径 + `freqs_cis_at_positions`）、`kairos/pipelines/diffsynth/_impl/models/action_physical_rope.py`（已逐位对拍） |
| Video scheduler：`FlowMatchScheduler(shift=5, sigma_min=0, extra_one_step=True, exponential_shift=True, mu=1.609)`，`set_timesteps` 内按 token 数与 latent 帧数重算 shift | 同上 pipeline 42-70；`calculate_shift` 公式在 `kairos/modules/schedulers/flow_match.py` |
| Action scheduler：平移版 `shift=5.0, sigma_min=0`；action 不做 CFG | 同上 |
| Head 接收投影前 time embedding（per-token [1,L,dim] 或标量 [1,dim]） | `kairos/modules/dits/kairos_dit_v2.py:518-534` |
| RoPE 频率按次现算、不注册 buffer（complex buffer 会被 `.to(dtype)` 砍虚部——我们踩过并修复的坑） | `kairos_dit_v2.py:715-730`（freqs 是普通属性） |
| 文本编码：chat template → processor(padding right, max_length 1024) → `hidden_states[-1]` → 丢弃前 97 token | `kairos/modules/text_encoders/wan_video_text_encoder_qwen3_5.py`（`prompt_template_encode_start_idx=97` 默认值） |
| GatedDeltaNet：`chunk_gated_delta_rule(q,k,v,g,beta, use_qk_l2norm_in_kernel=True)`，scale 走默认 `1/sqrt(256)`；g = `-exp(A_log)*softplus(a_proj(x)+dt_bias)` | `kairos/third_party/fla/layers/gated_deltanet.py:272-283`；`kairos_dit_v2.py:370` 构造 |
| CFG：负向 pass 为纯视频前向、作用在步前 latents、`nega + cfg_scale*(posi−nega)`、action 不引导 | `kairos_embodied_wam_pipeline.py:380-400` |

## 性能数据（bf16、真实权重、5 步、repeats 3 取中位数、seed=0，全部 finite）

| 契约 | token | 起点（GDN python 递推 + SDPA） | 终版（FLA kernel + SDPA/flex） | 提升 |
|---|---|---|---|---|
| 2 latent 帧 ×16×28 | 224 | 2.79s | 0.994s | 2.81× |
| 9 latent 帧 ×16×28 | 1,008 | 10.671s | 3.015s | 3.54× |
| 480×832 ×5 latent 帧 | 1,950 | 21.03s | 6.055s | 3.47× |
| 480×832 ×21 latent 帧（官方 demo 规模） | 8,190 | 未测 | 39.17s | — |

两轮优化，机制各不相同：

1. **GDN kernel 化（整体 2.8×–3.6×）**：GatedDeltaNet 的逐步 python 递推占 video 前向 38.8%（9 帧剖析：递推 0.773s / 前向 1.991s）。换成官方同源的 FLA Triton chunk kernel 后，单层从 0.0815s 降到 0.00171s（47.6×），占比降到 ~2.7%。我们的顺序 python 实现保留为对照基线，单元测试证明两者数值一致（rtol/atol 1e-2，含非零 g 的门控行为）。
2. **flex_attention BlockMask（仅长序列）**：窗口注意力若用 SDPA + bool mask，仍会计算全部 O(L²) 分数。flex 的带状 BlockMask 实测在 8190 token 时把单周期从 47.80s 降到 39.17s；但短序列反而亏（1950 token 慢 3%），故加阈值 L≥4096，精确交叉点〔待实测〕。真实权重 A/B：step-0 速度场 norm 1500.0548 vs 1500.0656（相对差 ~7e-5）。

## 数值级语义验证（2026-12-12，官方代码 vs 本实现）

在同一进程内加载官方 `Simple_Multi_DIT_Wrapper`（strict 加载 missing=0/unexpected=0，参数量 5,403,452,192 与 checkpoint 精确一致）与本实现，同输入同权重对比（`scripts/official_numerical_check.py`，结果 `results/official_numerical_check.json`）：

| 指标 | 首测 | 修复后 | real-only 对齐后 | 部署语义（Test 3） |
|---|---|---|---|---|
| 单步视频速度场 rel_l2 | 1.413 | **0（bit-exact，max_abs=0）** | 0（bit-exact） | —（video 前向同一） |
| 5 步联合循环 future latents rel_l2 | 1.854 | 1.05e-2 | **1.05e-2** | — |
| 5 步联合循环 real action rel_l2 | 0.630（结构性） | 0.630（结构性） | **7.2e-3**（norm 968.92 vs 968.69，max_abs=0.5 即 bf16 量化级） | — |
| 部署循环（infer_action）real action rel_l2 | — | — | — | **1.28e-2**（co-latent 1.66e-2；官方逐行复刻 vs 我们的实现，1 latent history + 3 future、32+32 动作/latent） |

首测发现并修复 4 个真实 bug（各自官方依据 file:line 见 progress.md 03:58 条目）：

1. **unpatchify 通道布局错误**（主凶）：Head 输出 reshape 少了 patch 通道维拆分序 `(pf,ph,pw,c)`（官方 `aceworld_dit_3_1_pre.py:1955-1960`）。
2. **GDN 输出门控顺序反了**：我们 `o_norm(o·silu(g))`，官方 kernel 是 `(RMSNorm(o)·w)⊙silu(g)`——先归一后门控（`fla_local/modules/fused_norm_gate.py` kernel + `gated_deltanet.py:311`）。
3. RMSNorm 未按官方 kernel 在 fp32 内完成 `x_hat*weight` 再单次 cast。
4. t-调制链未按官方 fp32 autocast + 单次 cast 对齐。

随后按官方 real-only 联合循环语义重写 action 路线（progress.md 11:03 条目）：`predict_action` 去掉 latent co-run（官方非 co 路径只有 real 单域流），action 侧只消费当前步 video K/V 的 **history 帧** token（官方联合 flags `video_attend_action=False`、`action_attend_video_mode='history'`：mixed 层 action 只见 history 视频、GATED 层不见视频）。两段式（video 先行 → cache → action）与官方逐层联合在数学上严格等价，因为 video 从不 attend action，官方 mixed 注意力可分解为逐流计算。这一步顺带揪出**第 5 个 bug**：`ActionDiT.forward` 给 `block.project` 传的是时间嵌入 `t` 而非 `t_mod`（调制错误地经 broadcast 加到全部 6 个 chunk 上）——此前所有 action 输出的调制都是错的，逐层探针（`scripts/official_action_probe.py`：encoder/freqs/权重/输入全部 bit-exact、唯独 q 在 block0 即发散）定位。修复后 real action rel_l2 从 0.630 → **7.2e-3**。

**video-stream 等价性依据**：官方 mixed 层中 video 部分输出与纯 video 前向完全一致（video 不 attend action），crosscheck 实测 0.0。

## LIBERO 闭环批测（2026-12-13，官方部署语义）

闭环链路 = 官方 `tools/closed_loop_benchmarks` 协议（`evaluation/server.py` + `run_libero.py` 同款请求/执行合同）+ 我们的 `kairos_rocm` policy 服务（`scripts/libero_policy_server.py`）：

- **policy 核心**：`KairosWAM.predict_action_deploy` = 官方 `WanVideoPipelineACE.infer_action` 镜像。单次视频 prefill（`latents=[清洁 history | 高斯 future]`，per-token timestep `[0 | 1000]`，K/V 缓存一次）+ 5 步 `[UAS-256 | latent-32]` mutual co-denoise；物理 FPS RoPE（video fps=20/3、action/co-latent fps=20、base 16、offset 1）；UAS 输入 mask 每步重置；噪声合同与官方逐位一致（独立 CPU fp32 generator，co 用 seed+1）。
- **prompt**：每请求按官方 conditioning 链构建（`kairos.inference.embodiment_prompt` + `task_prompt`，公开 `embodiment_mapping`），embodiment prefix + 原始任务指令，Qwen3.5-9B 常驻逐请求编码。
- **对拍**：官方 `infer_action` 逐行复刻 vs 我们的实现 real action rel_l2=1.28e-2（`results/official_numerical_check.json` Test 3；残差=注意力后端差异经 co-denoise 耦合传播，与 Test 2 同类）；部署循环 0.57s vs 官方复刻 1.45s（单视频 prefill 收益）。
- **批测**（`results/libero_deploy_t{0-4}.jsonl` + 双视角 1024×592 逐帧标注录像 `results/libero_deploy_t{0-4}_ep0.mp4`）：libero_spatial t0–t4、episode 0、seed 0、220 步上限、execute 24/horizon 36（与旧批测完全同协议）：

| task | 旧语义（0/5） | 部署语义 | 步数 | policy 调用 |
|---|---|---|---|---|
| t0 黑碗（盘与烤盅之间→盘上） | false | **true** | 74 | 4 |
| t1 黑碗（烤盅旁→盘上） | false | **true** | 115 | 5 |
| t2 黑碗（桌面中心→盘上） | false | **true** | 93 | 4 |
| t3 黑碗（饼干盒上→盘上） | false | **true** | 103 | 5 |
| t4 黑碗（柜顶抽屉→盘上） | false | **true** | 147 | 7 |

旧批测（`results/libero_batch_t{0-4}_ep0.jsonl`，real-only 联合循环 + 整数 RoPE）为 0/5；换成官方部署语义后同一协议 **5/5**。旧跑法还有个批测级 bug：服务端把启动时 `--prompt` 固定用于所有请求（5 个任务共用一条指令）——现按官方合同逐请求编码。

## LIBERO 闭环全量批测（2026-12-14，512 渲染 → 策略 256）

全量 4 suite（各 10 任务 × episode 0/1 + 少量 seed 补跑），渲染 512×512、策略输入 INTER_AREA 缩回 256×256，其余协议与上节完全一致。结果文件 `results/libero_hd_libero_{spatial,object,goal,10}_t{0-9}[_ep1|_seed1].jsonl`（+ 逐跑 `.log` 与标注 mp4）：

| suite | ep0 | ep1 | 合计 | 备注 |
|---|---|---|---|---|
| libero_spatial | 10/10 | 10/10 | **20/20** | |
| libero_object | 10/10 | 10/10 | **20/20** | |
| libero_goal | 8/10 | 7/10 | **15/20** | t5/t9 另有 seed=1 补跑 0/2（该两任务对此 seed 不稳） |
| libero_10 | 1/10 | – | **1/10** | 220 步预算伪影，见下 |

结论：**HD 渲染 + 缩回不改变成功率**（与 12-13 256 基线逐 suite 相同），仅提升录像可读性。

### libero_10 步数预算与剩余能力缺口（2026-12-22 失败分析）

9 个失败 run 全部为 220 步打满超时（无提前 done）。以 `--max-steps 400` 重跑后 **5/10 成功**（成功 run 用时 212-293 步：t0=272、t1=264、t4=227、t6=212、t7=293），证实 1/10 主要是**预算伪影**：当前部署语义每阶段 ≈ 5-6 次 policy call（24 步/call），双物体任务需 240-300 步，官方默认 `--max-steps=220` 装不下。

剩余 5 个任务在 400 步下仍失败（t2/t3/t5/t8/t9），共性是**精细放置/收尾动作**：t2 摩卡壶已放上炉灶、灶已点燃，但结束时刻夹爪仍抓着壶未完成释放（step 393 帧证据）；t3/t9 需关抽屉/微波炉门，t5 书入隔层，t8 双壶上灶。另有 goal t5/t9 的 3/3 一致失败：策略用夹爪**从上方下压**代替水平推（推-动作行为缺失）。证据：`results/analysis_*_rerun.jsonl`、`results/analysis_libero10_ms400_t*.jsonl` + mp4。

### 官方发表协议复测（2026-12-26，execute 16）

上游确认发表协议与 `run_libero.py` 默认值不同：predict 36 / **execute 16**、各 suite 预算 spatial 220 / object 280 / goal 300 / libero_10 **520**（`evaluation/full_suite.py`，一键 `examples/libero/run.sh`）。按发表协议重跑（episode 0/seed 0）：libero_10 同样 **5/10，且成功任务集合与 exec 24 完全相同**（t0=279、t1=293、t4=239、t6=219、t7=284）；goal t5/t9 @300 仍败。即：**预算截断结论与锚定粒度无关，剩余失败是协议无关的行为缺口**。证据：`results/analysis_*_official_protocol_*.jsonl`；讨论见上游 issue #10。

## 上游互动（kairos-agi/kairos32）

- **PR #6**：官方 `run_libero.py` 增 `--record-video`/`--live`（原生 256 观测直接录制，策略管线零改动），mock-env 逐字节等价对拍见 `.pr_retest/RETEST_REPORT.md`。
- **PR #7**：`--native-view` demo 交互 viewer（Wayland GLFW/hard_reset/FREE 相机三修复，全部 scoped 到 flag）。
- **Issue #8 → 已修复**：我们报告发布件 checkpoint 过不了 `bound_run`/`reference.json` 字节数门禁且 header 缺 normalization metadata；上游 bdb03b7 改为直接支持发布件 + repo 打包 stats，已在本机复测确认（bound_run/model_identity/normalization_identity 全过 + 端到端闭环跑通）。

## 边界与已知问题（读数字前必读）

- **语义正确性**：视频 DiT bit-exact；联合循环（real-only 路径）rel_l2 7.2e-3；官方部署循环（SimpleWAM + co-denoise + 物理 FPS RoPE）rel_l2 1.28e-2，且该语义在 LIBERO 闭环 5 任务上 5/5 成功（见上节）。e2e 视频合成本地没有机器人数据集之外，闭环结果已提供端到端语义证据。
- 性能数字均未用 flash-attn/SageAttention；GDN state 走 float32、RoPE 走 float64 complex，这两处不随模型 dtype 缩。
- flex/SDPA 阈值（4096）介于两个实测点之间，精确交叉点未测。
- `causal_conv1d` 编译版未安装（ROCm 编译风险），FLA 的 PyTorch 回退足够。
- CFG 只实现了官方非合并分支；`cfg_merge`（batch 翻倍合并 pass）未实现。
- 所有 bench 的 repeats 输入 seed 固定，但跨运行输出 norm 会有波动（5 步采样对 ~1e-4 级 kernel 数值差混沌放大，A/B 实证见上）。

## 自测问题（答不上来说明文档没写清楚，欢迎提 issue）

1. 为什么 GDN 换 kernel 能提速 3×，而 flex 只在长序列有用？（提示：热点剖析的占比 vs 注意力的计算量随 L 的增长）
2. 官方文本编码为什么要丢前 97 个 token？丢弃发生在哪一步之后？
3. 一次 `predict_action` 调用里，SWA/DSWA mask 建了几次？为什么能复用？
4. RoPE 注册成 complex buffer 会出什么问题？官方是怎么规避的？

## 官方依据清单

- [Kairos 3.2 官方权重 ModelScope 页](https://modelscope.cn/models/ACERobotics/Kairos3.2-WAM-14B-Generalist)（SHA 与 HF 模型卡一致）
- [Kairos 3.2 官方完整代码仓库 kairos-agi/kairos32](https://github.com/kairos-agi/kairos32)（3.2 推理/训练/复现全套源码；我们 13 项契约对拍的官方依据）
- [Kairos 3.1 官方仓库（kairos-agi/kairos-sensenova，现 DAXIAORobotics/kairos）](https://github.com/kairos-agi/kairos-sensenova)（3.1 推理代码 + vendored FLA；模型卡 `kairos-model` 链接 404 见 [Issue #65](https://github.com/kairos-agi/kairos-sensenova/issues/65)）
- [官方 docs/INFERENCE.md](https://github.com/kairos-agi/kairos32/blob/main/docs/INFERENCE.md)（默认 5 步 / sigma_shift 5.0 / CFG 关闭 / 448×256 / 30Hz——与我们独立推导一致）
- [Qwen3.5-9B ModelScope 页](https://modelscope.cn/models/Qwen/Qwen3.5-9B)（四分片 SHA 清单）
- [Wan2.2 TI2V-5B ModelScope 页](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B)（VAE）
- 本仓库 `results/*.json`：所有数字的原始测量文件；`progress.md`：全部过程的追加式记录（含失败与修正）。
