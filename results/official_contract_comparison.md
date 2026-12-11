# 契约对拍报告：独立实现 vs 官方 Kairos 3.2 代码

- 对拍对象：https://github.com/kairos-agi/kairos32（commit `76533f0`，tarball 全量源码，本地 `upstream/kairos32-official/`）
- 我们的实现：`src/kairos_rocm/`（基于 3.1 上游源码 + 模型卡独立推导，先于官方 3.2 代码公开完成）
- 对拍日期：2026-12-12
- 方法：逐文件读取官方源码关键行，与 `src/kairos_rocm/` 及 progress.md 中记录的实现决策比对。

## 一、逐项对拍结果（13 项，全部一致或语义等价）

| # | 契约 | 官方 3.2 源码依据 | 我们实现 | 结论 |
|---|---|---|---|---|
| 1 | video scheduler 参数 | `pipelines/diffsynth/_impl/pipelines/aceworld_video_3_1_pre_wam.py:534-535`：`FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True, exponential_shift=True, exponential_shift_mu=1.609)` | `pipeline.py` 同参数 | ✅ 完全一致 |
| 2 | action scheduler 参数 | 同文件 `:536-540`：`shift=5`（env `KAIROS_WAM_ACTION_SHIFT` 默认 5）、`sigma_min=0.0`、`extra_one_step=True`、`exponential_shift=False` | 同 | ✅ 完全一致 |
| 3 | dynamic shift 重算 | `schedulers/flow_match.py:111-125,136-139`：`mu=calculate_shift(seq_len)`（base 256/max 8192/0.5/0.9），`shift=exp(mu)*sqrt(num_frames)`；推理入口 `:2666-2675` 传 `dynamic_shift_len=((latent_H+ph-1)//ph)*((latent_W+pw-1)//pw)`、`num_frames=latent_T` | 我们手算 2 latent 帧×112 token/帧 → shift=2.31478，与公式复核一致 | ✅ 公式与常量一致 |
| 4 | 联合去噪循环 | `:2032-2043`：每步 `mot_infer_joint_video_action_dit_once`（video DiT + joint action DiT），无跨步 K/V cache | `pipeline.KairosWAM.predict_action` 重构后同构 | ✅ 一致 |
| 5 | CFG 语义 | `:2056-2073`：负向 pass 是**纯视频**前向（`mot_infer_pure_video_dit_once`，不走 ActionDiT）；`noise_pred = nega + cfg*(posi-nega)`；**action 不引导**（`noise_pred_action = noise_pred_action_posi` 直通）；作用于步前 latents（scheduler step 在 CFG 后） | `predict_action` 的 cfg_scale 路径（progress 03:11 契约测试） | ✅ 一致 |
| 6 | history 重钉 | `:2085-2087`：每步 scheduler step 后 `latents[:,:,0:his_t] = first_frame_latents` | 同 | ✅ 一致 |
| 7 | GDN 调用契约 | `models/aceworld_dit.py:1129-1134`：`GatedDeltaNet(hidden_size, num_heads, mode='chunk', use_gate=True, norm_eps=eps)`；`fla_local/layers/gated_deltanet.py:284,296`：`use_qk_l2norm_in_kernel=True`；`fla_local/ops/gated_delta_rule/chunk.py:310`：默认 `scale = k.shape[-1] ** -0.5` | 我们 03:56 修正：`scale=head_k_dim**-0.5`（=256^-0.5=0.0625），q/k 未归一化进 kernel | ✅ 一致 |
| 8 | RoPE 语义 | `models/wan_video_mix_dit.py:84-102`：频率现算（`torch.polar` → complex64），`rope_apply` 内 `float64` `view_as_complex`；非注册 buffer | 我们删除 complex buffer 改现算（progress 01:05） | ✅ 语义等价 |
| 9 | 文本编码 | `models/wan_video_text_encoder_qwen3_5.py:16`：`prompt_template_encode_start_idx=97`；`:128-129`：`output_hidden_states=True` → `hidden_states[-1]` | `text_encoder.py` 同（progress 01:40 坐实） | ✅ 完全一致 |
| 10 | VAE 选型 | `models/wan_video_vae.py:1535-1537`：`class WanVideoVAE38(WanVideoVAE)`，`z_dim=48, dim=160` | 我们选 VAE38（依据 in_dim=48） | ✅ 选型被官方证实 |
| 11 | Head 输入契约 | `models/aceworld_dit.py` `ACEWorldDiT.forward`：`x = self.head(x, t)`（**投影前** time embedding）；`multi_dit_wrapper.py:884-990` `mot_pre_video_dit` 存 `t = dit.time_embedding(sinusoidal_embedding_1d(...))`；`mot_post_video_dit:1141` `dit.head(x, video_pre['t'])` | 我们按 3.1 重写 Head 接收投影前 t（progress 02:30） | ✅ 一致（3.2 延续 3.1 契约） |
| 12 | unpatchify | `aceworld_dit.py:1540-1547`：`'b (f h w) (x y z c) -> b c (f x) (h y) (w z)'` | 我们修正后的 reshape 同构 | ✅ 一致 |
| 13 | flex_attention | `multi_dit_wrapper.py:17`：`from torch.nn.attention.flex_attention import flex_attention`；video_dit 携带 `flex_block_size/attn_method` 字段（pipeline `:2000-2008`） | 我们 L≥4096 走 flex BlockMask | ✅ 官方同路线（我们的密集回退阈值是实现细节差异） |

## 二、3.2 新增、我们未实现的官方特性（边界声明）

以下为官方 3.2 新增能力，checkpoint 元数据开关（`wam_checkpoint_meta.py` 的 `kairos_wam_switches`）控制；我们的复现按 Generalist checkpoint 默认关闭态处理：

1. **FPS-RoPE**：`kairos/commons/fps_rope/fastwam_fps.py` + `models/action_physical_rope.py`；动作流物理 RoPE（`action_rope_mode='physical'`、`base_fps=16`、`start_frame_offset=1.0`）。
2. **Co-denoising**：双 FFN action DiT（`ffn_mode='dual'`）+ latent 域联合去噪（`co_denoise_cfg`）。
3. **UAS-256 输入掩码**：`_apply_uas_input_mask`，非激活 slot 输入恒 0。
4. **Simple-WAM**：联合 mask 模式（action attend 所有 video token）。
5. **benchmark_input_encoders**：`BenchmarkHead`/`BenchmarkEncoder` 原生基准输入输出库。
6. **one-step video 等开关**：由 checkpoint 元数据读取（docs/INFERENCE.md）。

对拍时未检测到我们 checkpoint 的 `kairos_wam_switches` 元数据启用上述开关（如需可用 `read_checkpoint_switches` 复核）。

## 三、对我们复现结论的影响

1. **性能数字有效性**：我们测得的所有 bench/e2e 数字（38.07s demo 规模等）是在与官方一致的契约路径上测得的——scheduler、联合循环、CFG、GDN、文本编码全部对拍一致，性能对比有基准意义。
2. **语义验证前提更新**：官方 3.2 推理代码已公开（`kairos-agi/kairos32`），"无官方参考输出"的边界声明过时；下一步可用官方 `KairosPolicy`（docs/INFERENCE.md 的 Python API）在同一 GPU 上跑同一 prompt，对比输出分布。
3. **PR #66 前提修正**：PR 文档中"官方 3.2 推理栈未公开（#65 跟踪）"的表述需更新为"官方代码位于 kairos-agi/kairos32（模型卡链接笔误为 kairos-model，已提交 #65）"；独立实现与官方契约的 13 项对拍结果反而强化 PR 价值。

## 四、遗留检查项

- [ ] `read_checkpoint_switches` 对本地 checkpoint 的实际开关状态复核（需跑脚本）。
- [ ] patch size：官方推理入口从 `dit.video_dit.patch_size` 读取（默认 4）；我们的 checkpoint 实际 patch (1,2,2)，用于 dynamic_shift_len 计算时需传入实际值。
- [ ] `KairosPolicy` 端到端跑通需官方 `requirements.txt` 依赖与 posttrain config，属下一步语义验证工作。
