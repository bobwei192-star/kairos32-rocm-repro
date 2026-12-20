# PR #6 / #7 本地严格复测报告

复测日期：2026-12-16（北京时间 23:05–23:25）
复测对象：
- PR #6 head `7b01a8cc5808d3eb10ea203d0d4a36f300e6153c`（benchmark-safe 录制）
- PR #7 head `1d3ca8b9cc6f8e91ff56f67d913c8ade5bc8d6b6`（demo/debug native viewer）
- base `76533f053ffa0d284df6c231f618b607c5f3b3ab`

## 环境快照

- kernel `7.0.0-48-generic`；GPU Radeon 8060S gfx1151（容器内 DRI 不可见，走 EGL/软件回退）
- policy server 8008：`/home/aaa/kairos32-rocm-repro/checkpoints/Kairos3.2-WAM-14B-Generalist/model.safetensors`
- 官方契约字段缺失 → 复用 18008 shim 代理（注入 semantic_contract / model_contract / normalization_identity / evaluation_protocol 等，所有 identity 由官方模块从仓库打包文件算出，非伪造常量）
- LIBERO 环境：py3.10 prefix（robosuite 1.4.0 / mujoco 2.3.7 / cv2 4.10.0 / numpy 1.26.4）
- 复测脚本与原始输出：`/home/aaa/kairos32-rocm-repro/.pr_retest/`

## P0 — benchmark 一致性

### 单元级（严格，逐步动作序列对比）

脚本 `test_p0_equivalence.py`：mock env + 相同 predictions/anchor，直接加载 base / PR6 / PR7 的 `execute_chunk`，对比每一帧 `env.step(command)` 的 command 序列与 (used, success, done)。

| 场景 | 动作序列逐帧相同 | 结果相同 | 结论 |
|---|---|---|---|
| PR6 无 flag | ✅ | ✅ | PASS |
| PR6 `--record-video` | ✅ | ✅ | PASS |
| PR6 `--live` | ✅ | ✅ | PASS |
| PR7 无 flag | ✅ | ✅ | PASS |
| PR7 `--record-video` | ✅ | ✅ | PASS |
| PR7 `--live` | ✅ | ✅ | PASS |
| PR7 `--native-view` viewer hook | ✅ | ✅ | PASS |
| PR7 全部 hook 同时开 | ✅ | ✅ | PASS |

结果：`P0 RESULT: ALL PASS`。6 次 step 的决策与 command 在 base 与所有 PR 变体间逐字节相同。

### 端到端（5 模式汇总，同一 task/seed/episode）

固定 `libero_spatial task 0, seed 42, episode 0, max_steps 10, execute_steps 5`：

| 运行 | success | steps | policy_calls |
|---|---|---|---|
| A base 无 flag | False | 10 | 2 |
| B PR6 无 flag | False | 10 | 2 |
| C PR6 `--record-video` | False | 10 | 2 |
| D PR6 `--live` | False | 10 | 2 |
| E PR7 `--native-view` | False | 10 | 2 |

无 flag 时所有结果字段完全一致；开启录制/live/viewer 不改变步数与策略调用次数。

## P1 — 录像功能（PR #6）

产物（`out/C_pr6_record_ep0.mp4`、`out/live/preview.mp4`、`out/live/latest.jpg`）：

- mp4：512×336，fps 15，**11 帧 = 10 执行步 + 1 初始帧**（与 `compose_frame` 源码推导一致：256+256 宽，256+44+36=336 高）
- `[agentview | wrist]` 并排、带 step/policy_call/gripper/SUCCESS 标注
- `latest.jpg`：336×512×3；`preview.mp4`：每 policy chunk 后刷新
- 缺依赖路径：拦截 `cv2` import 后启动，`SystemExit: opencv-python is required for --record-video and --live` ✅（友好报错，非 traceback）
- `--record-video` 的 result JSON 含 `video` 字段，`--live` 不含（符合 diff）

## P2 — native viewer（PR #7）

- 静态：`hard_reset=not args.native_view`（无 flag 仍为官方默认 `hard_reset=True`）；X11 处理 `PYGLFW_LIBRARY_VARIANT=x11` + `pop WAYLAND_DISPLAY`；`launch_passive(env.sim.model._model, env.sim.data._data)`；FREE 相机从 agentview 位姿播种——全部 scoped 到 `--native-view`
- 拆分干净：PR6 中 `hard_reset` / `launch_passive` / `native_view` 出现次数均为 0
- 导入路径：拦截 `mujoco.viewer` 后导入 PR7 模块成功 → 无 flag 路径完全不碰 viewer
- 端到端：真实 `DISPLAY=:0` 下运行 `--native-view`，viewer 成功创建、运行中保持窗口打开（日志确认），10 步/2 调用完成后 SIGINT 优雅退出。stderr 有 MESA/GLX 警告（容器 GPU DRI 不可见，软件回退），不影响脚本逻辑
- viewer hook 的动作等价性已在 P0 单元级验证（PASS）

## 结论

PR #6 与 PR #7 在本地严格复测下全部通过：默认/benchmark 路径与 base 逐步动作等价，录制/live/viewer 功能产物符合设计，无 flag 时 benchmark 行为未被污染。拆分后两 PR diff 互相独立，可单独合入。

注：本次为 10 步短程复测（用于等价性与功能验证），非完整 episode 成功率评测；成功率类结论应参考生产环境长程批跑。
