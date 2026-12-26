# Kairos 3.2 ROCm 复现进度（progress.md）

追加式记录。每条包含时间、事实、证据/命令。未完成项不写“已完成”。

## 2026-12-26 — issue #10 上游回复披露发表协议 → 官方协议（exec 16）复测：结论不变

- **上游披露**（lowestbuaaer, 12-24）：发表数字协议 = predict 36 / execute 16，各 suite 预算 spatial 220 / object 280 / goal 300 / libero_10 520（evaluation/full_suite.py），一键 examples/libero/run.sh；承认 run_libero.py 默认值未文档化。
- **官方协议复测**（exec 16 + 各 suite 正确预算，episode 0/seed 0）：libero_10 **5/10 且成功集合与 exec 24 完全相同**（t0=279/t1=293/t4=239/t6=219/t7=284；t2/t3/t5/t8/t9 @520 仍败）；goal t5/t9 @300 仍败。结论：预算截断与锚定粒度无关（5/10 稳定），剩余失败是协议无关行为缺口（压-推、精细放置/释放）。已回帖 #10 并主动 offer 3 行文档小 PR（run_libero.py help 指向 run.sh/预算表）：issues/10#issuecomment-8086334349。
- 证据入库：results/analysis_{goal_t5,goal_t9,libero10_t*}_official_protocol_*.jsonl + mp4。README 新增"官方发表协议复测"节。
- 待上游：PR #6/#7 评审、#10 回复、（若接受）协议文档小 PR。

## 2026-12-22 18:30 — 上游 issue #10：libero_10 官方默认 220 步截断长程任务

- 提交 https://github.com/kairos-agi/kairos32/issues/10 ：220 默认下 1/10、400 步重跑 5/10（t4 仅差 7 步压线）、结构性论证（24 步/call × 5-6 call/阶段 ≈ 240-300 步/双物体任务）、剩余 5 失败为精细放置缺口、goal t5/t9 推-动作缺失；向上游提问论文发表数字所用 max-steps/execute_steps，建议在 run_libero.py 帮助文本记录推荐预算。仓库无 Discussions，用 issue（与 #8 一致）。
- 上游状态：#6/#7 仍无评审动静，main 仍 bdb03b7。

## 2026-12-22 — 失败模式分析：libero_10 1/10 与 goal 15/20 的根因

- **libero_10 的 9 个失败全部是 220 步打满超时**（steps=220、policy_calls=10），无一例提前 done。仅 t6 成功（212 步，压线 1 次调用余量）。
- 带录像复现三类代表任务（results/analysis_*_rerun.jsonl + mp4，帧样本 /tmp/analysis_*.png）：
  1. **goal t5 推盘子（3/3 全败）**：策略从盘子**正上方张开夹爪下压**（gripper≈1.0，step 88 起夹爪骑在盘沿上），不是水平推——盘子几乎原地不动，永远到不了炉子。纯能力缺陷（推的模仿缺失），步数预算无关。
  2. **libero_10 t2 开灶+摩卡壶（超时）**：**阶段 1 成功**（step ~130 灶点燃，红圈可见），但开灶耗到 call 6（~144 步），抓壶在 call 8-9 才发生，220 步耗尽时壶已抓住但未放到位。分阶段效率问题。
  3. **libero_10 t0 双物体入篮（超时）**：第一个物体（汤罐）~step 130-140 成功入篮，第二个物体已抓起搬运中，220 步耗尽。同"预算不够"类。
- **核心量化结论**：当前部署语义下每阶段/每物体 ≈ 5-6 次 policy call（24 步/call），两阶段任务需 ~240-300 步，而官方 run_libero.py 默认 --max-steps=220 装不下；唯一成功的 t6=212 步压线。libero_10 的 1/10 大概率是**步数预算伪影**而非能力缺陷（goal t5/t9 除外——那是推-动作缺陷）。
- **验证完成（ms400 批跑）**：libero_10 由 1/10 → **5/10**（t0=272 步 ✓、t1=264 ✓、t4=227 ✓、t6=212 ✓ 原始成功、t7=293 ✓）；"预算伪影"假设对 4 个任务成立（t4 仅需 227 步，离 220 只差 7 步）。剩余 5 个任务 400 步仍败（t2/t3/t5/t8/t9），共性为精细放置/收尾（t2 终帧：壶在灶上、灶点燃、夹爪 0.29 仍抓着未释放；t3/t9 关抽屉/门、t5 书入隔层、t8 双壶）。失败分类定案：① 预算伪影（4 个，ms400 解决）；② 精细放置/释放缺口（5 个，ms400 不解决）；③ 推-动作缺失（goal t5/t9，3/3 一致）。README 已更新；证据 results/analysis_*（rerun + ms400 的 jsonl/mp4）。
- goal 全量失败清单（ep0/ep1/seed1 合计）：t5 推盘子 3/3 败、t9 酒瓶上架 3/3 败、t0 开抽屉 ep1 败（ep0 成功，属波动）。

## 2026-12-20 12:00 — 仓库同步推送（882fb1a）：HD 全量批测入库 + 上游互动记录

- 上游 12-18 后无新动静（#6/#7/#8 零新评论，main 仍 bdb03b7，两 PR 均 OPEN）。
- 推送 origin main：HD 全量批测证据（174 文件：4 suite × 10 任务 × 2 ep + 补跑的 jsonl/log/mp4，61MB）、demo_spatial t0-t3 交互演示录像、.pr_retest/RETEST_REPORT.md（PR#6 等价性对拍报告）、清理旧 256 基线 mp4；README 新增"全量批测"表（spatial 20/20、object 20/20、goal 15/20、libero_10 1/10，HD 渲染不改变成功率）与"上游互动"节（PR #6/#7、issue #8→bdb03b7 修复确认）。198 files，commit 882fb1a。
- 未入库（调试产物）：MJDATA.TXT/MJMODEL.TXT/mjmodel.{xml,mjb}、.pr_retest 工作文件（pycache/out/shim.*）。
- policy server 8008 与 shim 18008 再次重启（后台任务方式；后台 observer 有 24h 寿命限制，长会话会到期被清，属已知模式）。

## 2026-12-18 21:40 — 上游 main 推进 bdb03b7（修复 issue #8）：复测确认 + 端到端跑通；PR #6/#7 无需更新

- **上游修复**：SpursLipu 按 issue #8 修复（bdb03b7）：`bound_run`/`reference.json` 改为支持发布件 checkpoint、normalization 改用 repo 打包 stats；新 env `KAIROS_CHECKPOINT_PROFILE`（默认 Generalist）替代 `KAIROS_NATIVE_PROFILE`，`native_model_identity` 改名 `model_identity`。维护者在 #8 点名要求拉最新 main 复测。
- **复测确认（发布件 native，无绕过）**：bound_run ✓（不再 Wrong checkpoint）、model_identity ✓（kairos 源快照校验，注意 manifest 更新后需同步拉 wam_checkpoint_meta.py/policy.py）、normalization_identity ✓（发布件直接算，不再依赖 header metadata）。端到端：bdb03b7 原版 run_libero.py + shim（仅注入本地 server 缺的 health 记账字段，checkpoint 门禁全 native）→ libero_spatial t0 30 步跑通、result_semantics 全链通过、记录含新 model_snapshot_sha256/normalization_identity。已回帖 #8：issues/8#issuecomment-7841649853。
- **PR 结论：代码无需更新**。bdb03b7 未动 run_libero.py，#6/#7 均 MERGEABLE；#6 已有等价性复测报告（12-16，mock-env 逐字节对拍 + 端到端，head 7b01a8c，报告在 .pr_retest/RETEST_REPORT.md）。#7（viewer）与本修复无交集。
- **运维**：server 8008 再次被会话清理杀死；nohup 方式在沙箱里同样活不过命令结束——必须用工具后台任务（run_in_background）方式启动才能存活。已重启（35ac7505），shim 18008 在跑（89eaad1）。

## 2026-12-16 10:10 — PR #6/#7 拆分落地 + 上游 issue #8（reference.json 漂移）

- **拆分执行**（维护者建议 + 用户批准）：PR #6 收窄为 benchmark-safe 录制（v3 commit 7b01a8c：只留 --record-video/--live，diff 不再碰 env 创建/reset，无 flag 时策略管线逐字节不变）；viewer 拆为独立 PR **#7**（分支 native-libero-demo-viewer，commit 1d3ca8b：--native-view + Wayland GLFW/hard_reset/FREE 相机三修复全部 scoped 到 flag），正文声明两 diff 互相独立可单独合入。#6 拆分说明评论：pull/6#issuecomment-7756344283。
- **录制-only v3 复验**：默认路径端到端 ✓；--record-video mp4 512×336（原生 256 渲染）✓。
- **上游 issue #8 已提**：https://github.com/kairos-agi/kairos32/issues/8 —— 发布件 Generalist checkpoint（HF/ModelScope，21,614,051,064 B，SHA 与模型卡一致）比 reference.json 期望（full 21,614,060,680 / portable 21,614,052,408）小 1,344/1,176 B → bound_run "Wrong checkpoint for selected native profile"；且发布件 header __metadata__ 只有 "format"，缺 qworld_uas_normalization / qworld_rc50_action_target_contract → normalization_binding 无法从发布件重建（打包的 Generalist normalization stats 与 manifest 校验倒是过的）。附复现与建议方向（更新 reference.json 或给发布件评测留逃生门）。

## 2026-12-16 09:50 — PR #6 评审往返：按反馈收窄为 256 原生录制 + demo viewer；HD 批测全量完成

- **上游评审**（SpursLipu, 2026-12-15）：欢迎功能，但担心 ① HD 渲染缩回 256 可能改变策略输入 ② hard_reset=False 影响评测行为；建议录制用原生 256 观测、HD/viewer 定位为 demo/debug。
- **v2 commit 692562b 已推**（分支 native-libero-viewer，PR 标题/正文经 REST PATCH 更新——gh pr edit 撞 GraphQL projectCards 弃用报错）：整体删除 `--render-size`（HD 渲染不再出现在 PR 里），`--record-video`/`--live` 直接用策略同款原生 256×256 观测张量写 mp4/jpg（输入路径零改动）；`hard_reset=False` 严格绑定 `--native-view`，其余路径保持 stock hard_reset=True。回复评论：https://github.com/kairos-agi/kairos32/pull/6#issuecomment-7756255069。
- **v2 复验**（server 重启后）：默认行为端到端 ✓；`--record-video` mp4 512×336（=原生 256 渲染 + 80px 标注边）✓。
- **HD 批测全量完成**（512 渲染→策略 256，results/libero_hd_*）：spatial ep0 10/10 + ep1 10/10；object ep0 10/10 + ep1 10/10；goal ep0 8/10 + ep1 7/10（另 t5/t9 seed1 补跑 0/2）；libero_10 1/10。与 256 渲染基线（10/10、10/10、8/10、1/10）一致——HD 渲染不影响成功率。
- **运维插曲**：批测收尾后 policy server（8008）与批跑进程全部消失；用 venv_whl_next（torch 2.15.0+rocm10.4.0a20261204，HIP）重启 `scripts/libero_policy_server.py` 恢复。之前一次"复验失败"实为 server 已死导致的 RemoteDisconnected，非补丁问题。

## 2026-12-14 19:45 — 上游 PR #6：run_libero.py 原生实时 viewer + HD 渲染 + 录制

- **PR 已发**：https://github.com/kairos-agi/kairos32/pull/6（分支 bobwei192-star:native-libero-viewer，commit ed9aa9c 经 contents API 直传，fork main=76533f0 与上游一致）。官方 run_libero.py 新增 4 个 opt-in 参数，默认行为逐字节不变：`--native-view`（launch_passive 实时窗口 + 20Hz 墙钟节流 + 跑完保持开窗）、`--render-size`（默认 256；≠256 时策略输入 INTER_AREA 缩回 256）、`--record-video`（标注 mp4）、`--live`（latest.jpg 原子写 + preview.mp4 每 chunk 刷新）。
- **三个 robosuite/MuJoCo viewer 坑（PR 正文逐条）**：① Wayland 会话 pyGLFW wheel 自动加载 wayland-only libglfw 鼠标崩 → import glfw 前 `PYGLFW_LIBRARY_VARIANT=x11` + pop WAYLAND_DISPLAY；② robosuite 默认 hard_reset=True 每次 reset 重建 MjSim → viewer 绑死旧对象画面冻结 → native-view 时 hard_reset=False；③ viewer 必须喂解包的 `env.sim.model._model/_data`，且相机必须 FREE（FIXED 忽略一切鼠标交互）——从 agentview 位姿（cam_pos0/cam_mat0）种子出 FREE 相机，起始视角与策略一致且可拖动缩放。
- **本机验证（ shim 代理法）**：官方 PolicyClient/semantics 对响应字段要求严（evaluation_protocol/action_output_head/health_semantics 全链校验），本机 ROCm server 缺官方记账字段 → /tmp/official_shim.py 薄代理（18008→8008）注入协议字段后三场景全过：A 默认行为无改动端到端；B `--native-view --render-size 512 --record-video` 交互窗口 + 1024×592 mp4 + SIGINT 优雅收尾；C `--live` 产出 latest.jpg/preview.mp4。附带发现：官方 Generalist reference.json 的 checkpoint_bytes（21,614,060,680 / portable 21,614,052,408）与 HF/ModelScope 发布件（21,614,051,064）差 1,344/1,176 字节，bound_run 字节数门禁过不去（发布件 header metadata 也无 qworld_uas_normalization，仅 'format'）——shim 用打包 normalization 文件算 identity 绕过，未向上游报（可能是 reference 滞后）。
- 本机增强脚本 scripts/libero_closed_loop.py 同款能力（FREE 相机拖动已由用户实机确认）。

## 2026-12-13 04:05 — 任务 C：部署语义对拍 Test 3 通过 + server 冒烟 + 批测启动

- **对拍 Test 3（官方 infer_action 逐行复刻 vs predict_action_deploy）通过**：real action rel_l2=1.28e-2 / max_abs=0.102（norm 45），co-latent rel_l2=1.66e-2；残差来源=视频 prefill 注意力后端差异（我们 dense SDPA vs 官方 flex BlockMask，448<4096 不走 flex）经 5 步 co-denoise 耦合传播，与 Test 2 的 7.2e-3 同类同量级。部署循环 0.57s vs 官方复刻 1.45s（2.5×，单视频 prefill 收益）。results/official_numerical_check.json。
- **发现并修复批测级 bug**：旧 server 把启动时 --prompt 固定编码、忽略每请求 prompt——5 个不同任务共用一个指令文本（0/5 成功率的嫌疑因素之一）。新 server 按官方 conditioning 链（kairos.inference.embodiment_prompt + task_prompt，映射全在公开 embodiment_mapping.py，config 里 REDACTED mapping_file 在 released 包中是死配置）每请求构建 prompt：`The video shows Panda robot operating with a single-arm configuration. The robot is observed in a composite view where the left region shows the front third-person camera and the right region shows the wrist camera. <task instruction>`，已离线逐字验证。Qwen3.5-9B 转为常驻（每请求编码，DiT 加载后仍剩 30.9GiB）。
- server 冒烟 PREDICT-SMOKE-OK（4.2s 首请求含预热；[36,256] 有限、活跃槽 [14..22,32]）。
- 批测启动：libero_spatial t0-t4、episode 0、seed 0、220 步上限、execute 24（与旧批测完全同协议），输出 results/libero_deploy_t{0-4}.jsonl + 双视角视频。

## 2026-12-13 03:37 — 任务 C：官方部署语义（SimpleWAM + 物理 FPS RoPE + mutual co-denoise）实现完成

- **官方部署路径确认**（读 upstream 源码）：闭环 eval 走 `wam_infer_mode='action'` → `WanVideoPipelineACE.infer_action`，**不是** infer_video_action_joint：① 单次视频 prefill（latents=[清洁 history | 高斯 future]，per-token timestep [0|video schedule max]，K/V 缓存一次供全部动作步）；② 5 步动作去噪在 [UAS-256 | latent-32] 联合序列上 mutual co-denoise；③ action 查询看全部 video token（`action_attend_video_mode='all_history_causal'`，mutual 下即 [video|action] 全可见全注意力）；GATED video 层无缓存 → action-only FA；④ UAS 输入 mask 每步后重置非活跃槽为 0；⑤ 噪声合同：每张量独立 CPU fp32 generator（video+action 用 seed、co 用 seed+1）。
- **物理 FPS RoPE 语义**：video 位置 = arange(f)*base_fps/fps（fps=VAE 输入帧率；LIBERO bucket visual_512_256_20_20_37: video 20fps / stride 3 → fps=20/3，base 16，latent_T=4=1 hist+3 future）；UAS 段位置 = (arange(H)+1)*base_fps/4/action_fps（action_fps=20）；latent 段 = (arange(36)+1)*base_fps/4/co_latent_fps（co_latent_fps=20）；角度基 = video 时间轴 cache 第 1 行的 angle（同频网格）。`build_action_physical_rope` 与官方逐位一致（fps∈{20, 20/3, 30} max_abs_diff=0.0）；`freqs_cis_at_positions` 整数位置路径与 precompute 逐位一致。
- **实现**：primitives.py（freqs_cis_at_positions/build_action_physical_rope/apply_rope 支持批量 freqs）；model.py（VideoDiT.rope+forward_with_cache/prefill 加 fps 参数；DiTBlock.finish 加 CoDenoiseDomain 分段路由 co_real_len；ActionDiT.forward_deploy=官方 mot_infer_pure_action_dit_once_with_video_cache 镜像）；pipeline.py（KairosWAM.predict_action_deploy=官方 infer_action 镜像，保留旧 predict_action=Task A joint 路径）。
- **server 切换**：libero_policy_server.py → predict_action_deploy（LIBERO 合同参数），health/predict 返回 video_fps/vae_frames/co_latent_* 与新 policy_core 声明；libero_closed_loop.py boundary 声明更新（旧声明已过时）。
- **对拍 harness**：official_numerical_check.py 新增 Test 3（官方 infer_action 逐行复刻 vs predict_action_deploy，448 video tokens + 32+32 动作/latent 序列，LIBERO 式 UAS mask，seed=SEED+3000）。Test 1/2 重跑通过（velocity rel_l2=0.0；joint 5步 action rel_l2=7.2e-3 与既往一致）。Test 3 修复 mask_kwargs 重复传参后重跑中。

## 2026-12-13 04:28 — 任务 C 完成：LIBERO 闭环 5 任务 0/5 → 5/5（官方部署语义）

- **批测全成功**（results/libero_deploy_t{0-4}.jsonl + 双视角 1024×592 逐帧标注录像 libero_deploy_t{0-4}_ep0.mp4）：libero_spatial t0-t4、episode 0、seed 0、220 步上限、execute 24/horizon 36，与旧批测（0/5）完全同协议。步数：t0=74、t1=115、t2=93、t3=103、t4=147；policy 调用 4/5/4/5/7。
- 语义增量 = 旧 real-only 联合循环 → 官方部署语义：① SimpleWAM 单视频 prefill + 5 步 mutual co-denoise；② 物理 FPS RoPE（video 20/3 fps、action/latent 20 fps、base 16、offset 1）；③ 每请求官方 conditioning prompt（修复旧 server 固定 --prompt 的批测级 bug——5 个任务共用一条指令）；④ 官方噪声合同（独立 CPU generator，co=seed+1）。
- 对拍 Test 3：real action rel_l2=1.28e-2 / co-latent 1.66e-2（官方 infer_action 逐行复刻对照），部署循环 0.57s vs 官方复刻 1.45s。
- 备注：t0-t4 的 jsonl 里 policy_core_boundary 文本仍是批测启动前的旧声明（"embodiment prompt prefix omitted"），实际 server 侧已按官方逐请求构建 prompt（server 日志可证）；闭环脚本声明文本已修正，后续 run 起生效。
- README 已更新：契约表加部署循环/物理 FPS RoPE 两行、数值表加 Test 3 列、新增 LIBERO 闭环批测章节（0/5→5/5 对比表）、边界声明更新。
- 下一步：推送 + 上游 PR#66（kairos-sensenova 复现 PR）回帖同步闭环结果。
- **已推送**：commits 89a583c（旧语义 0/5 批测与环境工具）+ c4d99c6（部署语义实现 + 5/5 批测）→ bobwei192-star/kairos32-rocm-repro main。
- **上游 PR#66 回帖**（kairos-sensenova 已改名 DAXIAORobotics/kairos）：https://github.com/DAXIAORobotics/kairos/pull/66#issuecomment-7658684984 —— 部署语义逐条（含 file:line）、Test 3 对拍数字、0/5→5/5 对比表与仓库链接。
- 修正 PR#66 是 DAXIAORobotics/kairos 上的复现报告 PR（kairos-agi/kairos-sensenova 301 重定向到该库）。

## 2026-12-13 02:50 — 上游 lock 修复 PR 已发 + 全库完整性终验

- **LIBERO 源码 1116/1116 全部 git-blob-sha 校验通过**（两 worker 并行重抓 28 个损坏文件收尾；比官方 tar.gz sha256 校验更严，逐文件校验）。
- **上游 PR #5**（kairos-agi/kairos32）：lock 补 6 个 .msh 的 SHA-256（518→524），分支 patch-libero-lock，内容经 contents API 直传 fork（fork main=76533f0 与上游一致）；PR 正文声明 524 项已在全新安装上以 libero_spatial task 0 reset+warm-up 验证。refs #4（Issue #4 同日已发）。

## 2026-12-13 02:22 — 任务 B 完成：首个本机 LIBERO 闭环 episode 跑通

- **首跑结果**（results/libero_first_closed_loop.jsonl）：libero_spatial task 0（黑碗拾取放置），220 步 / 10 次 policy 调用 / 15.1s（~1.5s/调用含仿真），success=false（policy 语义未对齐官方部署版，预期内，见 policy_core_boundary 字段）。
- **录像**：results/libero_first_closed_loop_ep0.mp4（221 帧 / 20fps / 256×256，agentview 主相机）。闭环脚本已内置录像（cv2 mp4v，每 episode 一个文件）。
- **全链路验证**：MuJoCo EGL 渲染 → [agentview|wrist] 256×256+256 拼接 PNG → UAS-256 物理状态编码（14:23+32 槽）→ kairos_rocm real-only policy（GPU）→ 官方 codec 锚定解码（OSC scale [.05,.5]）→ robosuite OSC_POSE 执行 → env.check_success 判定。
- **最后一里修复**：官方 run_libero.py 的 torch 2.6 safe_globals 白名单（np 初始状态数组）同步进 smoke/闭环脚本；torch.load weights_only 默认变更否则即炸。
- 损坏文件修复进度：worker B 14/14 OK（含 task 0 关键纹理 akita_black_bowl/texture.png 12.8MB）；worker A 进行中。全库 git-blob-sha 校验脚本（corrupt 清单生成）可复用。
- 上游反馈：kairos-agi/kairos32 issue #4（sources.lock.json 缺 6 个 .msh，附复现与缺失清单）；待 6 个 sha256 汇总后补 PR。
- 后续可选：多 episode/任务批跑、成功率先跑通后再评估语义对齐增量、把录像与结果同步 README/PR#66。

## 2026-12-13 00:22 — 任务 B 突破：LIBERO 安装完成 + policy 管线端到端打通 + 官方 lock 缺陷确认

- **LIBERO 源码收集完成并组装**：1116 blobs 中 1110 已收；**lock 必需 518/518 全部 sha256 校验通过**，staging 已 rename 为 `env/sources/LIBERO`（241MB）。`libero import OK, mujoco 2.3.7, robosuite 1.4.0`（LIBERO-INSTALL-OK）。
- **网络战术结论（补充）**：git clone --depth 1 HTTP/2 与 HTTP/1.1 均被代理掐（curl 92/56）；codeload tar.gz 同样；无任何端点支持 Range。最终收敛靠 **curl `--retry 80/120 --retry-all-errors` 无限重试**（每次 attempt 期望 ~7MB，平均文件 1-2 attempt 收敛）。fetcher 两处修复：0 字节文件 sha 校验死循环（`if data and` → `if`）；curl 直写目标路径。
- **官方 `sources.lock.json` 缺陷（上游反馈素材）**：LIBERO 清单 518 文件**不含 6 个渲染必需 `.msh` 视觉资产**（kitchen_background_stove/living_room/tomato_sauce/akita_black_bowl/basket/desk_caddy 的 `*_vis.msh`，共 ~30MB）。按官方 setup.py 装完 → lock 校验全绿 → 首个 env reset 即 `ValueError: resource not found ... akita_black_bowl_vis.msh`。已向上游提 issue/PR；本机用 scripts/libero_fetch_msh.py 补抓（2/6 已到）。
- **policy 管线端到端打通（PREDICT-SMOKE-OK）**：server 实例（11:37 启动）健康；合成 canvas 单请求 2.0s 返回 [36,256] 有限动作块，活跃槽位 [14..22,32] 正确、inactive 全 0、absmax 1.003。烟测用官方 codec 合法编码：zeros(256) + 14:17 pos + 17:23 旋转列（列主序）+ 32 gripper openness（初版把 0-13 槽当活跃，400 "masked values must be zero"）。
- **闭环前置全部就绪**：policy server 8008 ✓ / LIBERO venv ✓ / EGL 渲染 ✓ / UAS codec 读取完毕（anchor 相对目标、OSC scale [.05,.5]、gripper 1-2*openness）。待最后 3 个 .msh（~14.5MB）即跑 libero_spatial task 0 首个闭环 episode。
- 脚本新增：scripts/libero_fetch_msh.py（6 资产直抓）、scripts/predict_smoke.py、scripts/libero_env_smoke.py。

## 2026-12-10 23:41 — 权重切换到 ModelScope，16 连接重试

- ModelScope API 确认三个官方仓库存在且 SHA 一致：
  - `ACERobotics/Kairos3.2-WAM-14B-Generalist/model.safetensors`：21,614,051,064 B，SHA-256 与 HF 模型卡相同。
  - `Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth`：2,818,839,170 B。
  - `Qwen/Qwen3.5-9B` 四个分片大小与 HF 一致。
- 已停止旧 hf-mirror 的 aria2 任务（PID 2344795/2344802/2344812），未影响其他会话。
- 新一轮 ModelScope 下载采用 aria2c `--max-connection-per-server=16 --split=16`，继续复用本次任务自己的断点文件；短暂 DNS 失败后 ModelScope 已恢复 200。
- 截至停止前累计：Kairos 568 MB、VAE 515 MB、Qwen shard4 345 MB（`du -h` 实测）。

## 2026-12-10 23:41 — checkpoint 结构对拍达到验收线

- 命令：`PYTHONPATH=src venv/bin/python scripts/check_checkpoint.py results/checkpoint_header.json`
- 结果：expected 1,965 / checkpoint 1,965；参数 5,403,452,192 / 5,403,452,192；missing=0、unexpected=0、shape_mismatch=0。
- 过程修正：
  - 文本/时间嵌入从嵌套 `embeddings.*` 改为 checkpoint 的顶层命名。
  - Gated DeltaNet 按 3.2 实际权重放宽：key×2、value×4（例如 q/k [5120,2560]、v/g [10240,2560]、o_norm [512]）。
  - 该对拍报告保存在 `results/checkpoint_mapping.json`。

## 2026-12-10 23:41 — CPU 单元测试修复中

- 手算 Delta Rule 测试已对上：`S = [[0],[3]]`，`q^T S = 0` 与参考实现一致。
- Gated DeltaNet 与顺序参考实现对比已通过。
- 小模型 Video prefill / Action 双流 forward 尚有一个 cross-attention mask 广播问题，修复后跑 `tests/test_primitives.py`。

## 2026-12-11 00:01 — CPU 结构测试全部通过

- 命令：`PYTHONPATH=src venv/bin/python tests/test_primitives.py`
- 结果：`4 tests passed`。
- 新增实现：
  - `src/kairos_rocm/primitives.py`：RMSNorm、RoPE、SDPA Attention、FLA 兼容 ShortConvolution、Gated DeltaNet 顺序参考。
  - `src/kairos_rocm/model.py`：VideoDiT / 双流 ActionDiT / 历史-未来 mask / benchmark 变体包装。
  - `src/kairos_rocm/pipeline.py`：官方 FlowMatchScheduler 公式与 5 步动作采样入口。
  - `scripts/load_checkpoint.py`：meta 初始化 + safetensors assign 加载。
  - `scripts/bench_gpu.py`：HIP GPU 基准脚本，记录形状、dtype、耗时、峰值显存。
- 过程修正：
  - CrossAttention 的 K/V 必须来自 context，而不是动作/视频 token；这是官方 DiTBlock 语义。
  - Video GATED 层不产生 action 可用的 softmax K/V；Action DiT 在这些层回退 action-only。
  - Robot state 按 3.1 官方 `RobotStateEncodeToContext` 逻辑 append 到 context。
- 下载状态（23:58 实测）：Qwen shard4 24% 且 3.5–4.0 MB/s；VAE 40% 约 0.38 MB/s；Kairos 6% 约 0.10 MB/s。已用 Clash 代理和 aria2 16 连接重试。

## 2026-12-11 00:45 — Kairos 主权重与 VAE 完成并校验

- Kairos `model.safetensors`：21,614,051,064 B，SHA-256 `652396a8493abbfeef1eb78972d67ec3d744f7c92839bbaeebca9e6f0aa501d8`，与模型卡一致。
- Wan2.2 VAE `Wan2.2_VAE.pth`：2,818,839,170 B，SHA-256 `20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36`（官方模型卡未提供该文件哈希，只记录文件级 SHA）。
- Qwen：shard4 已完成；分片 1–3 正在 ModelScope 16 连接补齐；`tokenizer.json` 13MB 已补齐。
- 真实 checkpoint CPU 加载成功：1,965 张量、5,403,452,192 参数、video 903 / action 1,062 张量，0.68s meta+assign 加载（`results/load_cpu_report.json`）。
- GPU 首跑连续暴露 meta 非持久 buffer 问题：RoPE buffer 在 assign 加载后仍是 meta；已加 `realize_rope()` 并重试 FP32 benchmark。

## 2026-12-11 01:05 — GPU FP32 全前向首次跑通，但发现并修复 RoPE buffer 被 dtype cast 破坏的 bug

- 第三次 GPU FP32 benchmark（后台任务 `b0ucesag8`）exit 0，输出 finite：
  - load 4.89s、first_run 4.41s、repeat [1.465s, 1.456s]、峰值显存 22.18GB、`finite: true`（`results/gpu_bench_fp32.json`，形状 1×48×(1+1)×16×28、context 64、horizon 8、5 步）。
- **但该份数字作废（不作为有效性能数据）**：日志出现 `UserWarning: Casting complex values to real discards the imaginary part`（触发点 `torch/nn/modules/module.py:1374`，即 `Module.to()`）。定位到根因：我们在模型里把 RoPE 频率注册成 complex buffer，`KairosWAM.__init__` 的 `.to(dtype=float32)` 把 complex64 砍成实部，RoPE 退化为"只乘 cos 不旋转"。输出仍 finite，但语义是错的。
- 修复（对齐官方语义）：官方 `kairos_dit_v2.py:123-131` 每次 forward 现算 RoPE（float64 polar → complex 乘法），**不注册任何 buffer**。据此删除 `VideoDiT._realize_rope/realize_rope` 与 `ActionDiT.rope_freqs` buffer，`ActionDiT.rope()` 改为按次现算；`KairosWAM` 不再调用 `realize_rope()`。
- 修复后 `tests/test_primitives.py`：`4 tests passed`。
- 经验记录（写 PR 用）：complex buffer + `.to(dtype)` 是隐形破坏点；非持久 buffer 在 meta+assign 加载后仍是 meta。两个坑都指向同一结论：跟随官方"频率现算"更安全。

## 2026-12-11 01:15 — 修复后 GPU FP32 有效数据（首个可入档的实测）

- 环境：AMD Radeon 8060S（gfx1151），ROCm 10.2 PyTorch 2.14，FP32，真实权重 `Kairos3.2-WAM-14B-Generalist`（21GB safetensors，SHA 已验）。
- 形状契约：video latent 1×48×(1 history+1 future)×16×28，context 64 tokens，proprio 256，action horizon 8（latent 32 维 + real 256 维），FlowMatch 5 步。
- 数据（`results/gpu_bench_fp32.json`）：
  - cold load（meta+assign → GPU）：4.89s；
  - first_run（含 kernel 预热）：2.29s；
  - warm repeats：1.544s / 1.532s，中位数 1.544s（1 个 prefill + 5 个 action 去噪步 = 0.648 cycles/s）；
  - 峰值显存 22.18GB / 62GB；
  - 输出 finite ✓，latent norm 78.89 / real norm 610.60。
- 复核说明：complex-cast 警告出现 0 次（grep 计数）；本组数字与坏 RoPE 版本的输出 norm 不同，证明旋转已生效。repeat 之间输入随机张量未固定 seed（形状一致，计时有效；输出 norm 不做跨次对比）。

## 2026-12-11 01:25 — GPU BF16 有效数据（同一形状契约，仅 dtype 不同）

- 对比契约：同权重文件、同形状（1×48×2×16×28、context 64、horizon 8）、同 5 步，仅 dtype 换 bfloat16。
- 数据（`results/gpu_bench_bf16.json`）：
  - load 4.81s；first_run 2.40s；warm repeats 0.717s / 0.711s，中位数 0.717s（1.394 cycles/s）。
  - 相对 FP32（1.544s）：**2.15×**。
  - 峰值显存 21.88GB（含 load 阶段 fp32 assign 峰值；bf16 常驻约一半），输出 finite ✓。
- 边界：GDN 递推内部仍按 FLA 语义走 float32 state，RoPE 走 float64 complex；这两处不随模型 dtype 缩。complex-cast 警告 0 次。

## 2026-12-11 01:40 — 9 帧 BF16 数据 + Qwen3.5 文本契约坐实 + VAE 类确认

- 9 帧 BF16（`results/gpu_bench_bf16_9frames.json`）：latent 1×48×(1+8)×16×28，warm 中位数 2.454s（0.407 cycles/s），峰值显存 21.88GB，finite ✓。同 2 帧 0.717s → 帧数 4.5×，时延 3.4×（注意力/GDN 随 token 线性以上增长，符合 SWA/GATED 结构预期）。
- **Qwen 文本契约坐实（官方源码，不再靠猜）**：`wan_video_text_encoder_qwen3_5.py` 的官方流程 = chat template（system+user，`add_generation_prompt=True`）→ processor（padding right，max_length 1024）→ `output_hidden_states=True` 取 `hidden_states[-1]` → **丢弃前 `prompt_template_encode_start_idx=97` 个 token**（`kairos_4b_wam_config.py` 只传 `from_pretrained`，其余全默认）。paper 里"thinking disabled / discard chat-template prefix"的官方落点就是这个 97；之前 8/13/15 token 的三种猜测作废。
- 本地环境：transformers 5.17.0 原生支持 `Qwen3_5ForConditionalGeneration`（import 实测 OK）。
- 新增 `src/kairos_rocm/text_encoder.py`：按官方契约实现 Qwen3.5-9B 文本编码（system prompt 为官方默认视频描述模板）。
- VAE：上游 `wan_video_vae.py` 含 `WanVideoVAE38`（z_dim=48, dim=160，对应 Wan2.2 TI2V-5B VAE，4×16×16 压缩），模块只依赖 einops/torch/tqdm，可独立复用。已写 `scripts/vae_smoke.py` 装载 `Wan2.2_VAE.pth` 并在 GPU 编/解码冒烟（in_dim=48 与 VideoDiT 一致）。依据边界：上游公开 pipeline 写死 `WanVideoVAE`（z_dim=16，4B 时代），3.2 官方推理管线未公开；选 VAE38 的依据 = 3.2 checkpoint `in_dim=48` + Wan2.2 VAE 仓库已按官方模型卡下载。

## 2026-12-11 02:10 — VAE 全链路打通：48×3×16×28 与 VideoDiT 契约严丝合缝

- `results/vae_smoke.json`：RGB 3×9×256×448 → latent **48×3×16×28**（(9-1)/4+1=3 帧、256/16=16、448/16=28、48 通道），decode 还原 3×9×256×448，finite ✓。
- 耗时（bf16，未分块）：load 3.07s、encode 6.63s、decode 43.0s（decode 的 Python 逐块循环是已知热点，列入后续优化）。
- 中途三次失败均已修复：官方 `encode(videos, device)` 的 items 是 `[C,T,H,W]`；`VideoVAE38_.encode` 需要 5D `[B,C,T,H,W]`；`patchify` 报错信息本身正确。
- 附带发现（官方源码）：`kairos_dit_v2.py` 的 RoPE 频率是普通属性（非 buffer），CPU 上按次 `.to(device)` —— 与我们的"现算"方案语义等价。

## 2026-12-11 02:30 — 按官方契约重构推理循环（三处语义修正 + 一起下载事故）

- **联合循环重构（结构性）**：官方 `infer_video_action_joint`（`kairos_embodied_wam_pipeline.py:323-450`）每步都跑 video DiT（video latent 每步演化）+ joint action DiT，无跨步 K/V cache；每步后把 history 帧重新钉回 `first_frame_latents`。我们原来"prefill 一次 + 5 步 action-only"与之不符 → 重写 `pipeline.KairosWAM.predict_action` 为官方逐步联合循环（`mot_infer_joint_video_action_dit_once`，`mot.py:1188`）。
- **Scheduler 参数坐实**：video = `FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True, exponential_shift=True, exponential_shift_mu=1.609)`，且 `set_timesteps` 内按 `calculate_shift(tokens_per_frame)` 与 `sqrt(latent_frames)` 重算 shift（112 token/帧、2 latent 帧 → shift=2.31478）；action = `shift=5.0, sigma_min=0.0` 平移版。全部与手算复核一致。
- **Head 契约修正**：官方 Head 接收**投影前**的 time embedding（per-token 为 [1,L,dim]，标量为 [1,dim]，`kairos_dit_v2.py:518-534`）；我们原来传 4D t_mod 且 4D 分支数学错误（未被执行过所以未暴露）→ 按官方重写。
- **unpatchify 修正**：原 reshape 把 grid 维重复计入，正确形 `[B,f,h,w,c,pf,ph,pw] → permute → [B,c,f*pf,h*ph,w*pw]`。
- CPU 验证：4 tests passed；小模型端到端 `predict_action` 输出 shape/finite 全对。
- **Qwen 下载事故与修正**：早前"多 --out"命令实际只下了 1 个文件且**内容错位**——本地 shard4（5,276,436,216 B）的 SHA `db6f444b…` 与 ModelScope 官方 **shard1** 完全一致（官方 shard4 应为 3,325,995,712 B / `b62b0c4c…`）。即：本地 shard1 正确、shard4 装的是 shard1 的内容、shard2/3 缺失。已删错文件、按官方哈希清单重下 2/3/4（aria2c 16 连接直连，任务 `b0a60ozro`），完成后逐个 sha256 对拍。
- 经验：**官方哈希必须以 API 清单为准逐文件对拍**，"大小相同"不代表内容正确；本轮如果只对拍 shard1 会漏掉 shard4 的错位。

## 2026-12-11 03:00 — 重构后 GPU 正式数据（官方联合循环，可入档）

- 测量契约：真实权重；每步 = 1 次 VideoDiT 前向（per-token timestep + history 重钉）+ 1 次 joint ActionDiT 前向（消费当步 video K/V）；5 步 FlowMatch（video exponential shift / action shift=5）；repeats 输入不固定 seed，形状固定；complex-cast 警告 grep=0。
- 数据（results/ 下三份 JSON）：
  - `gpu_bench_fp32.json`：2 latent 帧（1+1）×16×28，load 4.84s、first 6.74s、warm 中位数 **6.167s**（0.162 cycles/s）、峰值 22.29GB、finite ✓。
  - `gpu_bench_bf16.json`：同形状 BF16，warm 中位数 **2.79s**（0.358 cycles/s）、峰值 21.88GB、finite ✓；BF16/FP32 = **2.21×**。
  - `gpu_bench_bf16_9frames.json`：9 latent 帧（1+8）×16×28，warm 中位数 **10.671s**（0.094 cycles/s）、峰值 21.88GB、finite ✓。
- 与 02:30 前旧数据的差异原因：旧循环只 prefill 一次 + action-only 5 步（不符合官方语义），时延被低估；新数据是官方契约下的有效基准。对比边界：均为未分块、未用 flex/flash 注意力（SDPA + python GDN 递推），CV 把手优化留待下一阶段。
- 官方 demo 默认形状（480×832、81 RGB 帧 → latent 21×390 token/帧）尚未测量；按 9 帧 10.7s 外推约在分钟级，留作下一步（GDN python 循环是首要热点）。
- 测试套件扩到 6 项：新增小模型端到端联合循环（含 Head/unpatchify/history 重钉）与 scheduler 官方数值手算复核（action σ 序列精确到 1e-6、video exponential shift 精确到 1e-9），`6 tests passed`。

## 2026-12-11 03:20 — 单步热点剖析（9 帧 BF16，Task #8 优化依据）

- `results/profile_step_bf16.json`（`scripts/profile_step.py`，真实权重，min-of-3，torch.cuda.synchronize 计时）：
  - video forward_with_cache：**1.991s**（占比 ~98%）
  - joint action forward：0.041s
  - GDN 递推单层（1008 token）：0.0966s × 8 个 GATED 层 = 0.773s = **video 前向的 38.8%**
  - 单步估计 2.032s × 5 步 = 10.16s，与 bench 实测 10.67s 互洽。
- 结论：首要热点是 GatedDeltaNet 的 per-token python 递推；次要热点是每层每步在 CPU 构建 [L,L] bool mask（SWA/DSWA）。这两项是 PR 里"独立实现→融合 kernel"的主线。
- 下载侧：Qwen shard2 完成在即（5.24/5.34GB），shard3/4 排队中。

## 2026-12-11 03:55 — Qwen3.5-9B 四分片全部通过官方 SHA-256 对拍

- ModelScope API 清单（直连）与本地 sha256 逐一比对：
  - shard1 5,276,436,216 B / `db6f444b…` ✓（本地原 shard1 本来就是对的，早前"错位"的是 shard4）
  - shard2 5,335,161,512 B / `31c7d7e2…` ✓
  - shard3 5,368,717,440 B / `7ec36ba3…` ✓
  - shard4 3,325,995,712 B / `b62b0c4c…` ✓（重下后正确）
- 至此三组大文件（Kairos 21GB、Wan2.2 VAE 2.8GB、Qwen3.5-9B 四分片）全部下载完成且校验通过；aria2 控制文件 0 残留。

## 2026-12-11 02:56 — 全组件端到端跑通（VAE→Qwen→联合去噪→VAE 解码，gfx1151 bf16）

- 第 5 轮 exit 0（`results/e2e_real.json`；第 4 轮已跑通全链路，仅 JSON 序列化含 Path 对象报错，帧文件同内容已先行落盘）。
- 链路与耗时：VAE load 4.86s → Qwen3.5-9B load 12.66s → DiT 1,965 张量 load 12.97s → 文本编码 2.72s（context [1,23,4096]，官方 97-token 前缀丢弃后剩 23 token，finite ✓）→ VAE 编码 9 帧 256×448 历史 0.48s → history latent [48,3,16,28] → KairosWAM 联合去噪 5 latent 帧（3 history+2 future）、5 步 5.62s → 输出 finite ✓（latent_action_norm 3.894、real_action_norm 36.385）→ VAE 解码 0.80s → RGB [3,5,256,448]（2 latent 帧按官方 (T−1)/4+1 约定还原 5 帧）、范围恰 [−1,1]、finite ✓，帧落盘 `results/e2e_real.frames.pt`。
- 峰值显存 42.13GB / 62GB（高于纯 DiT bench 的 21.88GB，因 Qwen-9B bf16 ≈18GB 与 VAE 常驻同进程）。
- 时延互洽：5 latent 帧 5.62s 与 03:00 契约下 2 帧 2.79s / 9 帧 10.67s 的线性插值一致（SWA/GATED 结构下 token 数近线性）。
- complex-cast 警告 grep=0；本进程为单次 e2e 记录，性能契约仍以专用 bench JSON 为准。
- 说明：历史视频为合成渐变（本机无机器人数据集），语义正确性无官方参考输出（边界同第 4 节）。

## 2026-12-11 02:59 — 语义精修：官方 GDN 缺失的 1/√K scale + FLA Triton kernel 接入

- **官方调用现场坐实**（`upstream/kairos-main/kairos/third_party/fla/layers/gated_deltanet.py:272-283`）：官方 GatedDeltaNet 的 chunk 路径调用 `chunk_gated_delta_rule(q,k,v,g,beta, use_qk_l2norm_in_kernel=True)`，**不传 scale** → 走 FLA 默认 `1/sqrt(head_k_dim)`；q/k 以**未归一化**张量进 kernel，L2 norm 在 kernel 内部做。`kairos_dit_v2.py:370` 构造时不传 `head_dim` → 默认 256 → scale = 256^-0.5 = 0.0625。
- **我们原实现的偏差**：递推输出少乘 1/√256。幅度分析：后续 `o_norm`（RMSNorm）对正常数近似尺度不变，故对最终输出的实际影响仅来自 eps 项（1e-6 vs eps/s²≈2.56e-4，相对差 ~1e-4 级）——属语义精度问题而非量级错误；按官方契约修正。
- **修正**：`gated_delta_recurrence` 增加 `scale` 参数（None=纯递推，旧测试不变）；`GatedDeltaNet.forward` 补 `scale=self.head_k_dim**-0.5`（CPU 参考路径），与官方 kernel 默认值一致。
- **性能优化第一步（Task #8 主线）**：`pip install flash-linear-attention==0.6.1`（官方同源 Triton kernel，3.2 上游直接 vendored 同一套算子，`kairos/third_party/fla/ops/gated_delta_rule/` 共 980 行纯 Python/Triton、无编译依赖）。`GatedDeltaNet.forward` 在 CUDA 上走 `_fla_chunk(use_qk_l2norm_in_kernel=True)`，否则回退顺序参考。此前 profile 证明 python 逐步递推占 video 前向 38.8%（9 帧 bf16），这是它的替代。
- 新增 `test_fla_chunk_matches_sequential_reference`（GPU，未归一化 q/k 进 kernel vs 显式 l2norm+scale 的参考实现，rtol/atol 1e-2；fla 未装或无 GPU 时跳过）。套件扩到 7 项，`7 tests passed`。
- bench 重测链进行中（profile → 2 帧 → 9 帧 → 480×832，全部 bf16 同契约）。

## 2026-12-11 03:06 — FLA Triton kernel 生效：三契约 2.8×–3.6× 提速（Task #8 首个优化落地）

- 同契约重测（bf16、5 步、repeats 3、输入 seed=0、complex-cast 警告 grep=0，全部 finite ✓）：

| 契约 | python 递推（03:00/04:05 数据） | FLA kernel（本轮） | 提速 | 峰值显存 |
|---|---|---|---|---|
| 2 latent 帧 ×16×28 | 2.79s | **0.994s**（1.006 cycles/s） | 2.81× | 21.88→20.38GB |
| 9 latent 帧 ×16×28 | 10.671s | **3.003s**（0.333 cycles/s） | 3.55× | 21.88→20.38GB |
| 480×832，5 latent 帧（1,950 token = 390/帧×5） | 21.03s | **6.08s**（0.164 cycles/s） | 3.46× | 21.88→20.38GB |

- 热点验证（`results/profile_step_bf16.json`，9 帧）：video forward_with_cache **1.991s → 0.5104s（3.90×）**，与「GDN python 递推占 38.8% + kernel 化」的预判一致；action forward 0.045s。注：report 里 `gdn_recurrence_single_layer_s`（0.112s）是刻意直测 python 参考循环的对照基线，不再在 video 前向内执行；`gdn_share_of_video_forward` 字段自此失去原含义（>1 即为证据），保留仅为历史对照。
- **口径勘误（自查）**：480×832 → latent 30×52 → patch (1,2,2) 后 390 token/帧，5 帧 = **1,950 token**（此前误写 7,800，把 latent token 未除 patch）。修正后缩放结论更干净：1,950/1,008 = 1.93× token → 每步 1.216s/0.6006s = 2.03× 时延，**近线性**（FLA 消除了 python 递推的常数开销；剩余超线性来自 SWA/DSWA [L,L] mask 与注意力）。
- 输出 norm（本轮，seed 固定）：2 帧 latent 224.85/real 81.37；9 帧 670.14/58.52；480×832 844.53/95.02。与旧数据不可直接比（scale 修正 + kernel 数值差异 + 旧 norm 未入档）。

## 2026-12-11 03:11 — CFG 实现（官方非合并分支契约）

- 官方契约（`kairos_embodied_wam_pipeline.py:380-400`）：cfg_scale≠1 时负向 pass 是**纯视频**前向（`mot_infer_pure_video_dit_once`，不走 ActionDiT、不产 cache），作用在**步前** latents 上（scheduler step 在 CFG 组合之后）；`velocity = nega + cfg_scale*(posi−nega)`；**action 不做引导**（`noise_pred_action = noise_pred_action_posi` 直通）。
- 实现：`predict_action` 增加 `cfg_scale/negative_context/negative_context_mask` 参数；`negative_context` 缺失时显式报错（官方 inputs_nega 由调用方用空 prompt 编码，不静默回退）。
- 测试坑（已修）：首版断言「多步 CFG 与无 CFG 的 action 输出相等」是错的——CFG 改变 video 轨迹后，后续步 cache 随之改变，action 必然分叉；改为 num_steps=1 隔离（第 1 步 action 严格相等）。第二版仍挂：`seed=0` 时 `predict_action` 用自己的 generator 重生成噪声，与手算参考用的调用方张量不同值；改 `seed=None` 直通 + 统一 generator。
- 终版契约测试（`test_cfg_video_only_matches_manual_two_pass`）：第 1 步 action 严格相等 ✓；CFG 视频 latent 与手算 `nega + 2*(posi−nega)` 精确一致（1e-5）✓；无 CFG 路径与手算一致 ✓。套件扩到 8 项，`8 tests passed`。

## 2026-12-11 03:18 — e2e FLA 复验 + 官方 demo 规模基准 + 文本编码口径

- e2e 重跑（`results/e2e_real_fla.json`，同第 5 轮契约）：联合去噪 **5.62s → 1.775s（3.17×）**，context [1,23,4096] finite ✓，VAE 解码 [3,5,256,448] finite ✓，峰值 42.13GB（Qwen+VAE 同进程）。
- **文本编码口径拆解**：e2e 中 encode 65.3s 是 FLA Triton kernel 首次编译（冷 `~/.triton` 缓存，一次性，进程间复用磁盘缓存）；同进程第 2/3 次 encode 实测 0.15s/次（对照：装 FLA 前参考实现 2.72s，稳态提速约 18×）。独立三连测：1.39s（含残余编译命中）/0.15s/0.15s，shape 与 finite 不变。
- **官方 demo 规模首测**（`results/gpu_bench_bf16_480x832_81f.json`）：480×832 → latent 30×52 → patch 后 390 token/帧 × 21 latent 帧（1 history+20 future，对应 81 RGB 帧契约）= 8,190 token，bf16、5 步：first 50.6s、warm 中位数 **47.80s**（0.0209 cycles/s）、峰值 21.88GB、finite ✓（latent norm 1902.29 / real 75.06）。
- 缩放边界（写清，防误读）：21 帧 47.80s vs 5 帧 6.08s = 7.86×，token 比 4.2× → 超线性。机制：SDPA + bool mask 的窗口注意力**仍计算全部 O(L²) 分数**再被 mask 抑制（窗口只是正确性约束、不是算力节省）；官方快路径用 flex_attention BlockMask（`build_mot_attention_mask_info_dict_wrapper` 的 `flex_block_size/attn_method` 字段，pipeline.py:356-365）实现真稀疏带。我们的 SDPA+bool mask 是可移植回退——flex 升级是下一步优化（PR 已注明的边界）。
- GDN FLA kernel 随 token 近线性：本组未单独计时，但 5→21 帧若注意力线性则预测 video 前向 ~4.2×，实测超线性差值全部落在注意力/mask 侧，与机制解释自洽。

## 2026-12-11 03:55 — flex_attention 接入（阈值 ≥4096 token）+ A/B 语义对拍，demo 规模再快 1.22×

- 可行性（`scripts/flex_feasibility.py`，L=1008、20 头、bf16）：torch 2.14 flex_attention 在 gfx1151（ROCm Triton）可用；BlockMask 构建 0.098s；首次 torch.compile 5.17s；warm 0.0013s/层 vs SDPA bool-mask 0.026s/层（注意力算子本身 20×），输出最大差 0.0020（bf16 容差）。mask_mod 签名 torch 2.14 要求 4 位置参数 (b,h,q,kv)，首版 3 参报错已修。
- 实现三处：`Attention.attend` 识别 BlockMask 走编译版 flex；`model.build_video_masks` 生成含官方 history 约束的 SWA/DSWA BlockMask（CPU/短序列回退 dense bool）；`predict_action` 一次性构建、跨 5 步复用。
- 全 L 实测揭示非单调收益：L=1008 周期 3.029s（SDPA 3.003s，中性）、L=1950 周期 6.274s（SDPA 6.08s，慢 3%）、L=8190 周期 **39.17s（SDPA 47.80s，快 22%）**。原因：窗口注意力只在长 L 占比大；短 L 的 flex 编译守卫/BlockMask 开销入不敷出。据此加阈值 **L≥4096 才走 flex**（实测交叉点介于 1950 与 8190 之间，精确值〔待实测〕）；阈值下复测 9 帧 3.015s、480×5 帧 6.055s，回落 SDPA 水平 ✓（与 FLA 链 3.003/6.08 在噪声内一致）。
- **A/B 语义对拍**（`scripts/ab_flex_vs_sdpa.py`，真实权重、demo 规模 21 帧、同种子）：step-0 速度场 norm flex 1500.0548 vs bool 1500.0656（相对差 ~7e-5，bf16 kernel 容差内），finite ✓。bench 输出 norm 在不同运行间的波动（如 real_norm 58→73）为 5 步轨迹对 ~1e-4 速度差的混沌放大，非 mask 语义差异。
- 终版性能表（bf16、真实权重、5 步、repeats 3、seed=0、全部 finite）：

| 契约 | token | python GDN+SDPA | FLA+SDPA | FLA+SDPA/flex(≥4096) 终版 |
|---|---|---|---|---|
| 2 帧 ×16×28 | 224 | 2.79s | 0.994s | 0.994s |
| 9 帧 ×16×28 | 1,008 | 10.671s | 3.003s | 3.015s（9 帧 3.54× vs 起点） |
| 480×832 ×5 帧 | 1,950 | 21.03s | 6.08s | 6.055s |
| 480×832 ×21 帧（官方 demo 规模） | 8,190 | 未测（预计 >60s） | 47.80s | **39.17s** |

- 峰值显存全程 20.38–21.88GB / 62GB；GDN kernel 化 47.6×（0.0815→0.00171s/层，`results/profile_step_bf16.json`），其占比从 38.8% 降至 ~2.7%；剩余热点为 FFN/注意力线性层（架构固有）。

## 2026-12-11 04:05 — 交付物收尾

- 新增 `README.md`（PR 材料）：环境/复现命令、实现↔官方契约对照表（9 行，逐条给官方文件:行号）、终版性能表、边界清单、自测问题、官方依据清单（真实 URL）。
- flex A/B 证据：`scripts/ab_flex_vs_sdpa.py` 输出 max_abs_diff 0.109（速度场 norm 1500，场级相对差 ~7e-5，bf16 容差内）、finite ✓。
- 修正记录时间戳：此前两条条目误用未来时刻（04:10/04:40/05:20/05:45/06:20），已按产物 mtime 校正为 02:56/02:59/03:06/03:11/03:18，快照同步校正。
- 待办移交：向官方仓库（kairos-agi/kairos-sensenova）提交 PR/评论需用户操作（公开发布动作，未经授权不执行）；材料已齐：README + results/*.json + progress.md 全程记录。

## 2026-12-11 09:29 — 夜间重启恢复 + PR 草稿落盘 + 交叉点脚本就绪（继续收尾）

- 夜间机器重启（内核 7.0.0-44-generic → 7.0.0-48-generic）：原后台 e2e demo 任务被重新拉起后又因会话中断被杀（日志止于首次权重加载，无 JSON 产出）。08:57 起跑的那次运行确认未完成；09:29 重新提交同一命令（`e2e_real.py --height 480 --width 832 --history-frames 9 --future-frames 72`，输出 `results/e2e_real_demo.json`）。
- 新增 `PR_DRAFT.md`（本地草稿，不发布）：PR 标题（中/英）、可直接粘贴的中文正文（背景/契约对齐方式/性能表/边界/请求）、English TL;DR、发布前置步骤（license 核实、推仓库、回填 URL——均待用户授权）。内容全部取自 README/progress.md 既有数据，无新增断言。
- 新增 `scripts/measure_flex_crossover.py`（待 GPU 空闲后跑）：真实权重一次加载，10 个帧数档（2/5/8/10/11/13/15/17/19/21 latent 帧 ×390 token = 780–8190），分别强制 SDPA（`kmodel._FLEX_MIN_TOKENS=10**9`）与强制 flex（`=1`）各跑 min-of-3 次 video 前向，输出 `results/flex_crossover.json` 定位精确交叉点；覆盖阈值 4096 两侧邻域（3900/4290）。已核对 model.py:54 的守卫为调用时读模块全局，运行中改值生效。
- FP32 9 帧 bench（FLA+flex 终版路径，补 dtype 轴）排队在 e2e demo 之后。

## 2026-12-11 12:06 — 两次桌面卡死的内核日志诊断 + e2e 内存峰值修复

- 现象：11:26 与 12:00 两次硬重启，均由用户确认桌面卡死。
- journalctl -k 证据链（两次卡死同构）：e2e 起跑后 1–4 分钟 `ring gfx_0.0.0 timeout` × N → `Failed to evict queue 3`（不可回退点）→ `SMU: No response msg_reg: 12` 刷屏 → ~13 分钟后 `hung_task` 卡在 `amdgpu_dm_commit_planes`/`amdgpu_drm_release`（显示提交路径）→ 桌面冻结。具体时刻：09:30:16 timeout / 09:30:18 evict fail（e2e #2）；11:36:21–11:36:50 timeout ×5 / 11:36:52 evict fail（e2e #3，起跑 11:32，正处 21.6GB safetensors 加载阶段）。
- 内核版本边界（n=2，不下定论）：昨夜全部成功跑批在 boot -3（内核 7.0.0-44，12-07 起连续 4 天 uptime，仅 01:40 一次 ring timeout 且自动恢复）；今天两次不可回退卡死均在新内核 7.0.0-48。写清为「指向性观察」而非结论。
- 自查放大因素（e2e_real.py）：Qwen 9B 文本编码器（~18GB）编码 prompt 后全程驻留，14B DiT（21.6GB）在其之上加载，加载瞬间 GTT 常驻 ~42GB（e2e_fla 实测峰值 42.13GB）+ 桌面合成器占用，62GB GTT 池贴顶。
- **修复**：e2e_real.py 重排为 VAE 载入 → Qwen 载入+编码 → **del text_encoder + empty_cache** → DiT 载入 → 预测 → 解码；报告新增 4 个显存检查点（`free_bytes_after_{vae_load,qwen_load,qwen_release,dit_load}`），供下次运行验证峰值下降。py_compile 通过。
- 风险决策交用户：重跑 demo e2e 仍有驱动级卡死风险（evict fail 在内核侧，应用层无法保证避免）；系统级缓解候选：`amdgpu.gpu_recovery=1`（超时转复位）或回退内核 7.0.0-44（均需 sudo + 重启，用户操作）。

## 2026-12-11 12:18 — 断电事件取证 + 复现仓库公开 + ROCm issue 已提交

- **第三次故障升级为静默断电**（boot 12:01:24→12:10:19）：e2e #4（内存修复版）运行 ~3 分钟后整机断电；内核日志 12:01:42 后零消息，无 panic/thermal/shutdown 序列（journal 终止于 chronyd 行）。注意：该 boot 命令行已带 `amdgpu.gpu_recovery=1 amdgpu.noretry=0`。与前两次「ring timeout→evict fail→SMU 死」的软卡死不同，断电更像板级/电源固件保护（GMKtec EVO-X2），但发生在同一加载阶段，一并上报。
- **参数对照澄清**：所有 boot（含昨夜成功基线 7.0.0-44）命令行均带 `gpu_recovery=1 noretry=0`，参数恒定，故障差异只能归到内核版本/固件交互。
- **版本核对**：内核 7.0.0-48.48 与 linux-firmware 20260319 均为 apt 最新；ROCm 10.2 来自 PyTorch 2.14.0+rocm10.2.0 轮子（HIP 7.17.26434，无系统 rocm-core）。ROCm 10.0（2026-08-26）起为新一代版本线；PyTorch 已有 2.14.1/2.15.0——本机栈非绝对最新但为官方配对版本。
- **复现仓库已公开**：https://github.com/bobwei192-star/kairos32-rocm-repro（commit 174402e，34 文件，排除 checkpoints/ 与 upstream/）。
- **issue 已提交**：https://github.com/ROCm/TheRock/issues/10663（英文，环境表+两次软卡死时间线+静默断电+7.0.0-44 基线对照+3 个问题；ROCm/ROCm 已归档只读，issue 迁至 TheRock monorepo）。
- e2e #4 未产出任何数据（断电即止，tmpfs 输出丢失）。demo e2e 已 3 连败（冻结/冻结/断电），重跑暂停，等 issue 分诊或系统级缓解。

## 2026-12-11 23:53 — 六连败现象完整定案：三种死法 + 排除 OOM + 排除 GTT 容量

- e2e #6（13:19，带全量探针）失败过程首次被完整记录：13:19:35 各阶段打点（vae/qwen 加载→编码→qwen 释放 free=58.8GiB→**DiT 加载仅 2.6s（页缓存热）**）→ 13:19:56 predict 阶段 gpu_busy=100%、GTT 用量稳定 20.2GB → **13:20:16 ring gfx timeout（挂在 qoder-cn:cs0 队列，非 python 进程）** → 看门狗 2s 内杀 python → 内核复位链全部被日志捕获：`MES failed to respond to msg=RESET` → `failed to reset legacy queue` → `reset via MES failed and try pipe reset -110` → `Failed to evict queue 3` → `Failed to suspend process pid 20917` → **MODE2 reset 成功、SMU 恢复** → 复位摧毁所有用户态 GPU 上下文 → 全部 GPU 应用死亡（用户观察「所有应用死掉了」）。
- **OOM 排除（内核 OOM 计数=0）**：GTT 时间线显示失败瞬间 GTT 20.2/62GB、MemAvailable ~92GB 从未低于 88GB——零内存压力。「机器 OOM」观感实为 GPU 复位杀 GPU 应用。
- **GTT 容量假设排除**：挂时 GTT 空闲 ~42GB。gttsize=107520 未进入 cmdline（用户 grub 命令未生效/未执行，当前 GTT 仍 60.6GiB）——即使做了，数据也不支持容量是根因。
- 三种死法定案：① ring timeout→MES 复位失败→SMU 死→显示挂死（09:30、11:36，硬重启）；② 静默断电零日志（12:10）；③ MODE2 复位成功但应用全灭（13:20，本次，机器存活）。
- 共同触发因子修正：不止加载阶段——13:20 挂在 predict 阶段启动 20s 处；共同因子 = 大 GTT 常驻 + gfx ring 100% 饱和（无论加载还是计算）。
- 内核关联保持：7.0.0-44 四天零事故 vs 7.0.0-48 六连败（参数恒定 gpu_recovery=1 noretry=0）。devcoredump 提示曾生成于 /sys/class/drm/card1/device/devcoredump/data（默认保留 ~10min，未抓到，已过期限）。
- 日志资产：results/logs_20261211/{kernel.log, journal_all.log, gtt_timeline.csv, buddyinfo, vmstat, meminfo}。
- 待办：13:20 新证据（MES 复位失败链、qoder-cn:cs0 队列归属、OOM=0、GTT 时间线）补进 TheRock#10663；本地最可靠解 = grub 回退 7.0.0-44（仍在 /lib/modules）。

## 2026-12-12 00:15 — 内核回退 7.0.0-44 后 e2e #7 首次全链路跑通（demo 规模）

- **运行成功**：7.0.0-44 上首次 demo e2e（480×832、history 9 RGB→3 latent 帧 + future 72 RGB→18 latent 帧 = 21 帧 8190 token、5 步）全程无 GPU 内核事件（kernel.log 全程 grep `ring gfx.*timeout|Failed to evict` 计数 = 0），机器存活，全部输出 finite（latent_action_norm 2.509 / real_action_norm 34.789，decoded_range [-1, 1]）。
- **阶段耗时**：VAE 载入 4.4s → Qwen 载入 11.9s → 编码 2.6s → Qwen 释放（free 58.8GiB）→ DiT 载入 10.3s（free 38.4GiB）→ VAE 编码 1.4s → **predict 203.8s** → 解码 5.3s（[3, 69, 480, 832]，69 帧 RGB）。峰值显存 23.39GB / 62GB（内存重排修复生效：DiT 载入前 Qwen 已释放）。
- **203.8s 与 bench 39.17s 的 5.2× 矛盾已定位为冷启动伪影，非路径问题**：GTT 时间线分桶显示 predict 前 ~180s GPU busy 仅 10–24%（最后 ~30s 升到 89%，解码期 96%），总 GPU 工作量 ≈ bench 量级；`/tmp/torchinductor_aaa` 出现 6 个运行窗内新增文件 = inductor 冷追踪/部分缓存未命中；CPU governor 处于 powersave（刚开机）。即前半段 CPU 侧编译/追踪把 GPU 饿着，尾段全速。bench 39.17s 为热机缓存命中数字，两者不矛盾。
- 反向印证：48 内核上的失败（13:20）也挂在 predict 启动 ~20s——正处于同样的 CPU 编译/GPU 低占用阶段，与「大 GTT 常驻 + 该阶段内核行为」的失效模式吻合（44 存活，48 楔死）。
- 探针体系第 4 次实战验证：journal 全量 + kernel.log + 每秒 GTT 时间线 + 看门狗；本次时间线分桶（30s 粒度 GPU busy）是定位冷启动伪影的关键证据。日志：results/logs_20261212/（kernel.log、journal_all.log、gtt_timeline.csv）。
- 热机重跑（#8，同命令，输出 e2e_real_demo_warm.json）随即启动：加载全程 9.6s（页缓存热 vs 冷 26.6s），用于取得稳态 predict 数字入 PR 文档。

## 2026-12-12 00:27 — e2e #8 热机重跑：predict 38.07s 与 bench 39.17s 对上，冷启动伪影定案

- 同命令重跑（页缓存 + inductor 缓存热）：加载全程 9.6s（vs 冷 26.6s）→ VAE 编码 → **predict 38.07s（GPU busy 均值 92%，时间线实测）** → 解码 3.27s。outputs finite ✓（latent_action_norm 2.502 / real_action_norm 34.786，与 #7 的 2.509/34.789 同种子一致）、峰值 23.39GB、零 GPU 内核事件。
- **最终口径**：demo 规模全链路稳态 predict = 38.07s（5 步、8190 token），与纯 bench 的 39.17s 在噪声内一致（e2e 路径无额外开销）；冷启动首跑 203.8s 是一次性编译 + powersave 的运行环境伪影，两数字均入档。日志：logs_20261212/{kernel_warm.log, gtt_timeline_warm.csv}。

## 2026-12-12 01:20 — 官方 3.2 代码契约对拍：13 项全一致（kairos-agi/kairos32 @ 76533f0）

- 官方仓库下载方式修正：git clone 连续失败（HTTP/2 代理问题 + Empty reply），改用 codeload tarball 直下（148MB 完整，校验 tar -tzf 全列表可读），解压至 `upstream/kairos32-official/`。首份 tarball 只有 15MB 且 gzip 截断（14 项即断），重下后正常。
- 逐条对拍结果（完整版见 `results/official_contract_comparison.md`，含官方文件:行号）：
  - scheduler：video `FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True, exponential_shift=True, exponential_shift_mu=1.609)`（aceworld_video_3_1_pre_wam.py:534）；action `shift=5/sigma_min=0/extra_one_step/非 exponential`（:536-540）——与我们实现逐参数一致。
  - dynamic shift 重算公式与常量（base 256/max 8192/0.5/0.9、`exp(mu)*sqrt(num_frames)`）一致；我们手算 2.31478 与公式复核互洽。
  - 联合循环 / CFG（负向纯视频 pass、action 不引导、CFG 组合在 scheduler step 前）/ history 重钉：全部一致。
  - GDN：`use_qk_l2norm_in_kernel=True`（fla_local/gated_deltanet.py:284）、默认 `scale=k.shape[-1]**-0.5`（chunk.py:310）——与 02:59 的 scale 修正一致。
  - RoPE：现算 + float64 complex 语义一致；文本编码 97-token drop + hidden_states[-1] 一致；`WanVideoVAE38(z_dim=48, dim=160)` 在官方 wan_video_vae.py:1535 存在——VAE 选型被官方源码直接证实。
  - Head：`ACEWorldDiT.forward` 里 `self.head(x, t)`（投影前 time embedding），mot_pre_video_dit 存 `t = time_embedding(...)`——与 02:30 的 Head 修正一致。
  - unpatchify `'b (f h w) (x y z c) -> b c (f x) (h y) (w z)'` 一致；官方同用 flex_attention（multi_dit_wrapper.py:17）。
- 3.2 新增未实现特性（checkpoint 元数据开关控制，默认关闭态）：FPS-RoPE（action 物理编码）、co-denoising（双 FFN + latent 域）、UAS-256 输入掩码、Simple-WAM、benchmark_input_encoders。已在对照报告边界节声明。
- 文档修正：README.md 首段/边界/官方依据清单改为「官方代码已公开 + 13 项对拍一致」口径；PR_DRAFT.md 背景/对齐方式/边界/请求/TL;DR 同步重写，并新增 Issue #65 跟进评论草稿（中英，未发布，待用户授权）。
- 对拍方法边界：本报告为源码级逐行阅读比对（静态），非数值运行比对；数值级语义验证需跑官方 KairosPolicy，列为下一步。

## 2026-12-12 02:40 — 数值级对比验证：官方 DiT 可跑通，权重 0 缺失，但视频流发散（rel_l2≈1.41），定位到首个 GATED 层

- 方法：`scripts/official_numerical_check.py` 在同进程装载官方 `Simple_Multi_DIT_Wrapper`（KAIROS_ENSURE_LOAD_STRICT=1，pretrained_path=本地 checkpoint）与我们 `KairosWAM`（合计 ~43GB bf16，62GB 富余），公共输入 seed=0 固定（latents [1,48,2,16,28]、context [1,23,4096] 随机 bf16，不加载 Qwen/VAE）。Test1=单步视频速度场（官方 `mot_infer_pure_video_dit_once` vs `VideoDiT.forward_with_cache`）；Test2=联合 5 步循环逐行复刻官方 `infer_video_action_joint`（action_domain='real'，两 scheduler 对齐）vs `predict_action`。输出 `results/official_numerical_check.json`；诊断脚本 `scripts/official_layerwise_probe.py` → `results/official_layerwise_probe.json`。
- 权重侧完全对上：官方 video 4.053B + action 1.351B = **5,403,452,192 与 checkpoint 张量数/参数量精确一致**，strict 加载 missing=0 unexpected=0，两侧名级审计干净。**新发现：checkpoint 内含 benchmark bank**（`action_encoder_real.benchmark_encoders.*`、`head_real.benchmark_heads.*`、`proprio_encoder.benchmark_encoders.*`，6 benchmark × 3 模块），训练配置 `dit_config` 未声明——官方侧须 `benchmark_banks=True` 且 `head_real.select('simple')` 才能前向；两侧统一用 `simple` bank 权重（01:20 条目"benchmark_input_encoders 未实现"的说法需修正：官方已实现且 checkpoint 已带）。同进程还确认 total_parameters 与我们实现一致。
- 环境坑（官方代码在本机可运行的三个桥接，均脚本内 runtime patch、不改上游文件）：① 假 `fused_layer_norm_cuda` 模块（apex FusedRMSNorm 依赖，fp32 内核仿射 RMSNorm，conv 微测 0 误差）；② vendored `fla_local` 全套 triton kernel 用 `tl.make_block_ptr`，torch 2.14 ROCm triton 已移除该 API → causal_conv1d 换 F.conv1d 回退（微测 **bit-exact**）、`chunk_gated_delta_rule` 路由到 pip fla 0.6.1（方程一致、已在 e2e_real_fla 验证）、`layer_norm_gated_fwd` 换 fp32 torch 重实现；③ modelscope/megatron.core.parallel_state/apex._autocast_utils 打桩（仅 import 面）。
- 数字（bf16，rel_l2=‖ours−official‖/‖official‖）：Test1 速度场 **rel_l2=1.413、max_abs=10.03**（两侧 norm 283.5/283.7，finite ✓）→ 两输出基本不相关；Test2 final latents rel_l2=1.854（官方 norm 126.6 vs 我们 235.6）、**real action rel_l2=0.037**（max_abs=1.75）、latent 流只有我们有（官方非 co 路径仅 real 单域，无对照）。逐层探针：t-embedding rel 2.5e-3（autocast fp32 vs bf16 线性层级噪声）、text 0、**SWA/SWA/DSWA 前 3 块 ffn 分支 rel 5e-3~9e-3（attention/RoPE/mask/cross-attn 路径成立）**；发散从 block3（首个 GATED）进入：同输入下 GDN 模块 rel 0.242（conv 0、delta 核心 ≈0，可见差异在 o_norm），实际前向中该层 GDN rel 0.53（递归放大上游微小扰动）。
- o_norm 序探针（官方 layer_norm_gated_fwd 临时换成我们的 `rmsnorm(o·silu(g))` 序再复原）：最终速度场 rel 仅 1.4126→1.4130，**排序差异是真的（微测 0.24）但不足以解释 1.41**——src/kairos_rocm 的 GDN 输出范数序（先乘 gate 后归一）与官方（先归一后乘 gate，kernel 源码 `b_y=b_y·b_g·sigmoid(b_g)`）确实不同，是候选 bug 但非全部根因。**未解决**：delta-rule 在真实前向的近同输入下是否放大发散待 GDN 输入交叉馈入实验；官方 wrapper 把 block 前向内联进 `dit_block_forward_get_qkv`/attention wrapper（不走 `block.forward`），块级 in/out 无法 hook，只比到 ffn/xattn/gdn 分支粒度。
- 结构差异定性（与 01:20 契约对照互补，本次为实测）：官方非 co 联合循环 action 只跑 real 单域 32 token，mixed 层 action 只见 **history** 视频帧（`action_attend_video_mode='history'`、GATED 层完全不见视频）；我们把 latent(32)+real(32) 拼双流、real 能看到 latent token、action 每 SWA/DSWA 层消费同一步全量（history+future）视频 K/V cache；token 序官方 co 路径为 [UAS…, latent…]、我们为 [latent…, real…]，RoPE 索引相应错位。
- 下步：① GDN 输入交叉馈入定位剩余发散（官方块级 qkv/attention 输出需 hook `dit_block_forward_get_qkv` 内部模块或复刻其调用面）；② 确认后修 src/kairos_rocm 的 o_norm 序并重跑本脚本看 Test1 是否收敛到 1e-2 级；③ Test2 结构差异属实现路线差异（双流 co-run），除非决定改实现，否则以 notes 入档。

## 2026-12-12 03:58 — 官方数值验证收敛：三处语义修复后 Test1 bit-exact（rel_l2=0.000e+00）

- 修复清单（官方依据均为 `upstream/kairos32-official/` 内路径）：
  1. **GDN 输出门控序**（用户提供的官方实锤，本轮逐行对照确认）：`fla_local/modules/fused_norm_gate.py` kernel 计算 `b_y = b_x_hat*b_w` → `b_y = b_y*b_g*sigmoid(b_g)`，即 **y=(RMSNorm(o)·w)⊙silu(g)，先归一后门控**，全程 fp32、单次 cast 回 x.dtype；调用点 `fla_local/layers/gated_deltanet.py:311` `o = self.o_norm(o, g)`。我们原 `primitives.py` 写反（`o = self.o_norm(o * gate)`）。修复：`src/kairos_rocm/primitives.py:262-275` 改 fp32 链 `o32*rsqrt(mean²+eps)*w ⊙ (g*sigmoid(g))`。GDN forward 其余各项逐行对照全一致（官方 gated_deltanet.py:234-315 vs 我们 primitives.py:248-276）：q/k/v_proj+短卷积 silu（:238-255，conv activation='silu' :176-188）==；beta=b_proj.sigmoid（:267，allow_neg_eigval 关闭不乘 2）==；g=-exp(A_log)·softplus(a_proj+dt_bias)（:271）==；chunk 调用 use_qk_l2norm_in_kernel=True、不传 scale（FLA 默认 1/√K，:275-285）==；g_proj 无激活、silu 在 gated norm 内部（:310）==；o_proj（:315）==。
  2. **RMSNorm fp32 化**：`src/kairos_rocm/primitives.py:69-76` 改为 fp32 内部归一并乘 weight、单次 cast（对齐官方 norm kernel 的舍入点）。
  3. **t 链三重修复**：官方 `mot_pre_video_dit`（`multi_dit_wrapper.py:884`）在 `torch.amp.autocast('cuda', fp32)` 内（:896）构 **token 级** timestep（每帧 112 token：history 0 + future·t，:913-916）→ `sinusoidal_embedding_1d(...).unsqueeze(0)` 成 3D [1,L,freq_dim]（:917）→ time_embedding/time_projection → `unflatten(2,(6,dim))`（:918）→ :923-924 单次 cast bf16。我们 `model.py` 原为 bf16 帧-级路径；新增 `time_modulation_fp32` helper（fp32 autocast + token 级值 + 3D unsqueeze(0)），`forward_with_cache`/`predict`/`ActionDiT.forward` 三处接入。探针 t 相对误差 3.668e-03 → **0.0**。
  4. **unpatchify 通道布局（Test1 1.413 的主凶）**：官方 `aceworld_dit_3_1_pre.py:1955-1960` `'b (f h w) (x y z c) -> b c (f x) (h y) (w z)'`——token 末维是 **(pf, ph, pw, c)**；我们原 reshape 成 (c, pf, ph, pw)，把每个输出像素的通道块整体错位（权重 assign 加载无转置，布局必须与官方一致）。修复：`src/kairos_rocm/model.py` Head.unpatchify 改官方 (pf,ph,pw,c) 布局。
- **裁决路径**（`scripts/official_layerwise_probe.py`，本轮修正两个探针自身 bug 后定案）：① GDN micro-test 调用活模块触发了已注册 hooks，覆盖 forward 真值（757.2 假象）→ deepcopy 克隆并手动清 `_forward_hooks`；② manual 前向循环 else 分支漏 `out = gated`（块 3 finish 收到上个 SWA 块输出）→ 修正后链自洽；③ cross-head 裁决：官方流喂我们 head == 官方 head 同输入输出（6.089e-02 且与官方 head-on-official-stream 完全相同 → head 等价），唯一剩余差异在 unpatchify 读取端。换官方布局后：block00/03/31 hook rel 全 0、GDN micro out 0.0、Test1 全链 **0.0**。
- 修复前后数字（bf16，`results/official_numerical_check.json`，重跑 25.4s EXIT=0；notes 同步重写为 FIX 1-3 结论链，脚本内 10 条）：
  - Test1 速度场 rel_l2：1.413 → **0.000e+00（bit-exact，max_abs=0.0）**；GDN-order probe（官方侧 layer_norm_gated_fwd 临时换回旧序再复原）rel_l2=5.202e-02——量化"序+fp32 链"单独贡献，剩余 1.41 由 unpatchify 布局承载。
  - Test2 future latents rel_l2：1.854 → **1.052e-02**；Test2 video crosscheck（同一 final latents 纯视频速度）**0.0**。
  - Test2 real action rel_l2：0.037 → **0.630**。**这不是退步**：修复前 video 流自身错得离谱（1.413），action 差异被三个 bug 的偶然部分抵消掩盖；video 流修干净后（crosscheck=0.0），action 剩余差异完全暴露且定性为**结构性**——官方非 co 联合循环只跑 real 单域（32 token），mixed 层 action 只见 history 视频、GATED 层不见视频；我们双流 co-run（latent+real）+ real 可见 latent token + 每层消费同一步全量视频 cache；token 序官方 [UAS…,latent…] vs 我们 [latent…,real…]，RoPE 索引相应错位。非权重加载错误。
- `tests/test_primitives.py`：GDN 顺序参考实现按官方序同步（容差未放松），**8 tests passed**（PYTHONPATH=src，venv python）。
- runtime patch 边界不变：fla_local kernel 因 tl.make_block_ptr 移除仍走 F.conv1d 回退（bit-exact）+ pip fla 0.6.1 + fp32 torch 层归一重实现（本轮按官方序重写，micro-test 0.0）。

## 2026-12-12 11:04 — 联合循环对齐官方 real-only 语义：real action rel_l2 0.630 → 7.2e-3（第 5 个 bug：t vs t_mod）

- 背景与目标：03:58 条目遗留的 Test2 real action 0.630 定性为结构性差异（双流 co-run + 全量视频 cache）。本轮按官方非 co 路径语义重写 action 路线，目标 Test2 全指标 <1e-2 量级。
- **等价性论证（先想清楚再动手）**：读官方 `mot_dit_blocks_forward`（multi_dit_wrapper.py:1253-1517）+ `_build_mot_mask_mod`（multi_dit_wrapper_mask_utils.py:169-342）+ 联合循环体（aceworld_video_3_1_pre_wam.py:1960-2100）确认：官方配置（strict 加载实测：video_attend_action=False、action_attend_video_mode='history'、restrict_history_query_to_history=True、action 层全 FA、attn_method=flex）下 **video 从不 attend action** → 官方 mixed 层（SWA/DSWA 层 video+action 拼接联合注意力）里 video 部分的输出与纯 video 前向 bit 一致 → 我们的「video 先行 → 同步 K/V cache → action 消费」两段式与官方逐层联合**数学等价**，前提是 action 侧可见性与官方 mixed 掩码逐点一致：SWA/DSWA 层 action 只见 **history 帧** K/V（case 3：`av_visible = q_action & kv_video & kv_history`）+ 全部 action token；GATED 层走官方 split 分支（action_only@FA，不见任何视频）。
- **实现改动**：① `model.py ActionDiT.forward` 改 real-only 单流（去 latent co-run；encoder/head/proprio 的 bank 选择机制不变），新增 `video_history_tokens` 参数按官方掩码限制视频 K/V 可见性（None=全可见，仅旧测试兼容）；② `pipeline.py predict_action` 去 latent 流、返回 (future_latents, real_a)，每步传 `history_frames*tokens_per_frame`；③ 同步 4 个调用方（tests/test_primitives.py、scripts/e2e_real.py、scripts/bench_gpu.py、scripts/official_numerical_check.py）。
- **首跑仍 0.625 → 逐层探针定位第 5 个 bug**：`scripts/official_action_probe.py`（新增，官方联合 step-0 双侧 hook 对比）显示 encoder tokens/freqs/block 输入全部 bit-exact，但 **block0 的 norm_q 输出就发散**（我们 171.4 vs 官方 185.4）。权重逐张比对 bit-identical、`scripts/official_action_tmod_probe.py` 微探针证明 t/t_mod/调制/q 链在**相同输入**下 bit-exact → 唯一解释是前向实际喂错了调制值。根因：`ActionDiT.forward` 调 `block.project(x, freqs, t)` 传了时间嵌入 **t [1,1024]** 而非 **t_mod [1,6,1024]**——`(modulation + t)` 经 [1,1024]→[1,6,1024] broadcast 错误地加到全部 6 个调制 chunk（应为 modulation+t_mod）。该 bug 自首版就有（解释了改动前后 rel 几乎不变 0.630→0.625：分歧在 attention 掩码生效之前）。修复：model.py:516 改传 `t_mod`。VideoDiT 两处调用一直是 t_mod，未受影响。
- **修复后数字**（`results/official_numerical_check.json`，25.7s EXIT=0；8 tests passed）：
  - Test1 速度场 **0.0（bit-exact）**；Test2 video crosscheck **0.0**；GDN-order probe 5.202e-2（不变）。
  - Test2 future latents **1.052e-2**；**Test2 real action rel_l2 = 7.190e-3**（norm 968.92 vs 968.69，max_abs=0.5、mean_abs=5.3e-2——bf16 量化级噪声；此前 0.630/23.4）。四项全部进入 1e-2 量级，**对齐目标达成**。
  - 残余 7e-3 归因：官方 mixed 层走 compiled flex_attention（BlockMask 全序列），我们 video 部分走同 kernel、action 部分在 GATED 层走 SDPA 无掩码全注意力 + dense bool 可见性掩码——kernel 级 bf16 求和序差异，5 步循环轻微信号放大。
- 文档：README 对拍表加第三列（real-only 对齐后）+ 第 5 个 bug 记述；边界节「结构性差异」声明改为已对齐。
- 任务 B 并行启动：Python 3.10.19（uv）装好；官方 `tools/closed_loop_benchmarks/simulators/setup.py --install` 后台安装中（env-root=tools/closed_loop_benchmarks/env，pinned LIBERO 8f1084e + MuJoCo 2.3.7 + robosuite 1.4.0；libero 是 installer 首个 venv，robotwin/cuRobo 无 CUDA 12.6 预期失败不影响）。

## 2026-12-12 11:45 — 任务 B：LIBERO 闭环策略服务与 rollout 客户端落地（policy 侧 smoke test 通过）

- **协议复刻**：通读官方 `evaluation/{server,client,run_libero,libero_uas_codec,conditioning,normalization,slots}.py` + `checkpoints/Generalist/inference_config.json`（libero_published leaf：canvas 512×256、horizon 36、co_latent_horizon 36、fps 20/3、target_wh [512,256]）+ `normalization/libero.json`（q01/q99 stats 在公开仓库内 ✓）。
- **官方 Generalist 部署语义边界（如实声明）**：g32_model.validate 要求 SimpleWAM+mutual co-denoise+物理 FPS RoPE+UAS input mask 全开（训练配置语义，未实现，见已知未完成）；embodiment prompt 的 mapping 文件不在公开仓库（绝对路径 /KAIROS_vepfs-2/...）→ 官方 KairosPolicy 的 mmengine py config 亦不可得。故 policy 核心用我们的 real-only KairosWAM（官方 `infer_action` 非 SimpleWAM 语义：video 单次 t=0 前向 → K/V cache → action 5 步），外围协议全部官方（codec/stats/rollout）。
- **新增脚本**：
  - `scripts/libero_policy_server.py`（venv-rocm10 GPU）：官方 server.py 契约——物理 UAS-256 state 进、denormalized UAS chunk 出；官方 `normalize_q1_q99`/`denormalize_q1_q99` + libero.json stats、`Video_Resize_To_Target_WH`(keep_ratio, edge) 到 512×256、PROMPT_TEMPLATE（lerobot_posttrain_dataset.py:39 逐字引用，模块太重不便 import）；`predict_action` 新增 `active_action_slots`（官方 UAS input mask：初始噪声与每步 solver 后 inactive 置 0）。工程细节：kairos-main（VAE）与 kairos32-official（stats）同名包冲突 → 先 import VAE 再把 sys.modules['kairos'] 重指官方树 + stub 绕过 datasets/__init__（mmengine）；VAE 输入需 bf16；denormalize 的 mask 需广播到 (1,36,256)。
  - `scripts/libero_closed_loop.py`（LIBERO venv）：官方 run_libero.py rollout 协议逐行复刻——固定 init states、10 步 warmup、[agentview|wrist] 上下拼接（[::-1,::-1] 官方翻转约定）、`validate_controller` 契约校验、chunk anchor（每步用最新观测 decode_action）。
- **policy 侧 smoke test（合成 canvas，无需 LIBERO）**：/predict 1.6s；输出 [36,256] 有限、inactive slots 全 0、gripper slot ∈ [0.004, 0.64]（合法 openness）、active 范数 8.48。链路：PNG → resize → VAE bf16 encode 单帧 [48,1,16,32] → video 单帧 t=0 前向 → real-only action 5 步 → denormalize。
- **simulator 环境**：官方 setup.py 首跑死于网络中断（IncompleteRead，urllib 无重试）；改 curl -C - 断点续传下载 LIBERO.tar.gz 到 env/cache（setup.py 按 sha256 跳过已有文件）后重跑 --install；Python 3.10.19（uv）已装。

## 2026-12-12 15:40 — 任务 B：网络攻坚与安装路线改造（LIBERO venv 依赖全就绪）

- **本机网络画像（实测）**：github 全家桶（codeload/api/raw）单连接 ~20KB/s 且 >2MB 传输 1-2 分钟即被掐（curl exit 18/56/92、HTTP/2 stream CANCEL）；api.github.com blob raw 不支持 Range（200 全量）；公共 ghproxy（ghfast/gh-proxy/ghproxy.link/moeyy）不可达或对 codeload 不生效；raw.githubusercontent 与 jsdelivr CDN 直连被墙。**快通道只有两个：tuna PyPI（~1MB/s 稳定）、modelscope CDN（~430KB/s）**——LIBERO 原版代码仓在两者上均无镜像。
- **决策：LIBERO 源码走 api.github.com git/blobs 逐文件并行抓取**（scripts/libero_fetch_files.py）：短请求绕过长传输截断；6 并发（12 并发触发 GitHub 并发限流反复被掐）、每线程 keep-alive 复用、分块读 + 单 attempt 600s 预算、git blob sha 逐文件校验、断点续传（git-sha 比对跳过已有）、最终按 sources.lock.json 518 文件 sha256 全量校验后组装 staging。tree（1116 blobs / 423MB raw）已通过 gh api 拿到；小文件阶段已验证（3 分钟 136 个）；大文件（最大 12.8MB）单连接需 ~10 分钟，总体预计 1-3 小时后台跑。
- **LIBERO venv 依赖全就绪（tuna 镜像，连 wheel force-reinstall 都省了）**：python 3.10.19（uv）+ lock 全套 80 包（torch 2.6.0、mujoco 2.3.7、robosuite 1.4.0、numpy 1.26.4 等）+ robosuite-1.4.0 wheel 缓存（tuna 同 hash 路径，sha 校验过，setup.py 备用）。**EGL headless 渲染 smoke test 通过**（256×256 非空场景，llvmpipe 软渲染）——闭环渲染管线可用。
- **一键安装脚本** scripts/libero_install_only.sh：extract → 518 文件校验 → pip install -e → robosuite wheel force-reinstall → 版本/import 断言，FETCH-OK 后一键完成。
- tar.gz 直连循环已停（6 次尝试均 13-16MB 处被掐，与 blob fetcher 争带宽）。policy server 8008 待命。

## 已知未完成（2026-12-12 15:40 更新）

- ~~Test2 real action 0.630 结构性差异~~：**已对齐**（11:04 条目，real action rel_l2 7.2e-3）。

- ~~语义与官方数值一致性尚无官方参考输出~~：官方 3.2 代码已公开（kairos-agi/kairos32），13 项契约对拍已完成（results/official_contract_comparison.md）；数值级参考输出对比**已完成且收敛**（Test1 bit-exact、Test2 real action 7.2e-3，见 11:04 条目）。
- 官方 3.2 部署特性（FPS-RoPE / mutual co-denoise / Simple-WAM）未实现（UAS input mask 已于 11:45 实现，predict_action 的 active_action_slots）；按 checkpoint 默认关闭态处理。
- 本地 checkpoint 的 `kairos_wam_switches` 元数据开关状态未复核。
- flex/SDPA 阈值交叉点（1950–8190 token 之间）精确值〔待实测〕（scripts/measure_flex_crossover.py 已就绪）。
- causal_conv1d 编译版未安装：ROCm 编译有风险，FLA 的 PyTorch 回退已足够，留作可选优化。
## 13:01 HD 录像素材批跑（libero_spatial/object/goal ×10 任务）
- 画质修复：libero_closed_loop.py 渲染从 256×256 提到 512×512 原生分辨率（此前 256 渲染 + INTER_NEAREST 2× 放大导致模糊）；策略输入单独 INTER_AREA 缩回 256×256（服务器 target 512×256 不变，成功率不受影响）。
- 冒烟 spatial t0 成功（73 步）；全量批跑 30 任务：29/30 成功。
- 失败 2 个（均 220 步上限未完成）：libero_goal t5 push_the_plate_to_the_front_of_the_stove、t9 put_the_wine_bottle_on_the_rack。
- 素材：results/libero_hd_<suite>_t<N>_ep0.mp4（1024×592，双视角，含任务名/步数/成功标注）。
- 补跑：goal t5/t9 换 seed 1 重试仍失败（均 220 步上限），判定为该 checkpoint 的薄弱任务，素材合集用其余 28 段成功片段。
## HD 素材第二批（libero_10 ×10 + 三 suite ep1）
- libero_10 全任务：1/10 成功（仅 LIVING_ROOM_SCENE6 白马克杯放盘子），9 个失败（多目标/微波炉等复杂任务，220 步上限）——该 checkpoint 对 libero_10 明显偏弱。
- ep1（第 2 初始摆位）：spatial 9/10（t9 220 步压线成功）、object 10/10、goal 7/10（t0 开抽屉、t5 推盘、t9 酒瓶架失败）。
- 素材总量：成功片段 28(ep0) + 27(本批) = 55 段，均在 results/（libero_hd_*.mp4）。
## 14:52 原生实时仿真窗口（--native-view）
- 发现本机有显示会话（DISPLAY=:0 / wayland-0），mujoco 2.3.7 自带 mujoco.viewer.launch_passive 可用。
- libero_closed_loop.py 新增 --native-view：launch_passive(env.sim.model._model, env.sim.data._data)（robosuite 1.4 binding_utils 包装器需取 _model/_data），execute_chunk 内每步 sync 并节流至墙钟 20Hz，finally 中 close。
- 实测 spatial t0 端到端成功（73 步），窗口可自由拖动相机/缩放。
