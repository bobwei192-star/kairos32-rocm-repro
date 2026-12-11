# Kairos 3.2 ROCm 复现目标（target.md）

本文件是今晚无人值守任务的总目标与验收线。所有“已完成”记录写在同目录 `progress.md`，两者配套使用；`progress.md` 只追加事实和证据，不重复目标定义。

> 状态快照（2026-12-11 03:55）：清单 1–7 全部达成。三组大文件 SHA 对拍 ✓；结构对拍 1,965 张量零缺失 ✓；8 项单元测试全过（含 FLA kernel 数值对拍与 CFG 契约）；真实权重 CPU+GPU 前向 finite ✓；性能优化两轮落地：①官方同源 FLA Triton kernel 替换 GDN python 递推（kernel 化 47.6×，整体 2.8×–3.6×），②flex_attention BlockMask 接入并按实测加 L≥4096 阈值（官方 demo 规模 47.80→39.17s）。终版：2 帧 0.994s、9 帧 3.015s（vs 起点 10.671s = 3.54×）、480×832×5 帧 6.055s、官方 demo 规模（21 latent 帧）39.17s，全程 finite、峰值显存 ≤21.88GB。CFG 已实现（官方非合并分支契约）；全组件 e2e 去噪段 1.775s finite ✓。遗留边界见 progress.md「已知未完成」。

## 1. 总目标

在本机 AMD Radeon 8060S（gfx1151，ROCm 10.2 PyTorch 环境）上，用独立 PyTorch/HIP 实现跑通 Kairos 3.2 官方权重 `Kairos3.2-WAM-14B-Generalist`，产出可复现的推理证据与性能数据。这不是“只让进程活着”，验收以文件里的量化结果为准。

## 2. 今晚要完成的硬性清单

1. 权重与组件下载完整：
   - Kairos `model.safetensors`：21,614,051,064 字节，SHA-256 `652396a8493abbfeef1eb78972d67ec3d744f7c92839bbaeebca9e6f0aa501d8`。
   - Qwen3.5-9B 四个 safetensors 分片 + tokenizer/config，总大小与 ModelScope 文件列表一致。
   - Wan2.2 VAE `Wan2.2_VAE.pth`：2,818,839,170 字节。
   - 下载优先 ModelScope 官方 URL；断点续传可复用本次任务自己的 `.aria2` 控制文件。
2. 结构对拍通过：
   - `scripts/check_checkpoint.py` 对 1,965 个张量零 missing/unexpected/shape mismatch。
   - 该结果已达到一次；完整下载后仍需重复运行确认。
3. 单元测试通过：
   - Gated Delta Rule 手算步长测试。
   - Gated DeltaNet 实现与顺序参考实现对比测试。
   - Video DiT prefill、K/V cache、Action DiT 双流 forward 的小模型测试。
4. 真实权重首次前向：
   - 在 CPU 或 GPU 上加载完整 checkpoint，构造最小随机 latent/text/action 输入。
   - 记录所有输出 finite、输出 shape、峰值内存。
5. GPU 前向证据：
   - 使用 `/home/aaa/alpamayo2-edge-rocm-repro/venv-rocm10/bin/python`，设备 `gfx1151`。
   - 至少完成一次 Video prefill + Action 去噪循环。
6. 性能测量（暂用小分辨率/短序列契约，全部写明测量条件）：
   - cold load 时间、prefill 时间、单步 action 时间、K 步完整周期时间、峰值显存。
   - 同一形状/种子重复 ≥3 次取中位数。
7. `progress.md` 持续更新，每个完成项写：时间、命令、关键输出数字、失败原因与处置。

## 3. 今晚完成不了时允许的降级边界

- ModelScope/HF 网络失败可保留断点并在 `progress.md` 写清剩余字节和恢复命令，但不得宣称下载完成。
- 若 GPU 显存不足以加载全 FP32 权重，可将部分层分批 to(device)、或先做 BF16 结构验证；必须如实标注 dtype 和卸载策略。
- 不得声称“跑通官方模型”，除非真实权重前向已执行且输出 finite。
- 不得把未测数据写成性能结论。

## 4. 已知验证边界

- 官方 3.2 推理仓库缺失（Issue #65 已提交），因此这是独立实现：结构可对拍 checkpoint，但语义与官方数值一致性尚无官方参考输出。
- 论文未完全公开的推理契约（文本 token 截取、CFG、调度超参、归一化统计）按官方 3.1 代码推导，相关假设要保留 `〔待实测/待官方确认〕` 标注。
