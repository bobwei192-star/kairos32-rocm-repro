"""LIBERO closed-loop rollout client over the policy HTTP service.

Replicates the official tools/closed_loop_benchmarks/evaluation/run_libero.py
protocol: fixed initial states, 10 warm-up steps, [agentview|wrist] composed
256x256+256x256 image, physical UAS-256 state encoding, chunk anchor decoding
against the live observation each step.

Run inside the pinned LIBERO venv (tools/closed_loop_benchmarks/env/prefixes/libero):
  python scripts/libero_closed_loop.py --output results/libero_closed_loop.jsonl
Requires the policy service (scripts/libero_policy_server.py) on --url.
"""
import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/home/aaa/kairos32-rocm-repro")
sys.path.insert(0, str(REPO / "upstream" / "kairos32-official" / "tools" / "closed_loop_benchmarks"))
sys.path.insert(0, str(REPO / "upstream" / "kairos32-official"))

from evaluation.libero_uas_codec import (  # noqa: E402
    CONTRACT, GRIPPER_CONTRACT, decode_action, encode_state, state_from_observation,
    validate_controller,
)


def request_predict(url, path_query, payload, timeout=900):
    import urllib.request
    req = urllib.request.Request(
        url + path_query, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def png_bytes(image) -> bytes:
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def execute_chunk(env, predictions, anchor, observation, step_limit, frames=None,
                  wrist_frames=None, live_hook=None, viewer=None):
    predictions = np.asarray(predictions)
    if predictions.ndim != 2 or predictions.shape[1] != 256 or not len(predictions):
        raise ValueError("Expected a nonempty LIBERO UAS action chunk [T,256]")
    if not 1 <= step_limit <= len(predictions):
        raise ValueError("Execution limit must fit the predicted action chunk")
    success, done, used = False, False, 0
    for prediction in predictions[:step_limit]:
        step_start = time.monotonic() if viewer is not None else None
        current = state_from_observation(observation)
        command = decode_action(prediction, anchor, current)
        observation, _, done, _ = env.step(command.tolist())
        used += 1
        if frames is not None:
            frames.append(np.ascontiguousarray(observation["agentview_image"][::-1, ::-1]))
        if wrist_frames is not None:
            wrist_frames.append(np.ascontiguousarray(observation["robot0_eye_in_hand_image"][::-1, ::-1]))
        if live_hook is not None:
            live_hook(observation)
        if viewer is not None:
            # Canonical launch_passive usage: sync from the loop that steps physics,
            # and throttle to wall-clock ~20Hz.
            if viewer.is_running():
                viewer.sync()
            delay = 0.05 - (time.monotonic() - step_start)
            if delay > 0:
                time.sleep(delay)
        success = bool(env.check_success())
        if success or done:
            break
    return observation, used, success, bool(done)


def policy_view(image):
    """Downsample one rendered view to the 256x256 policy input size."""
    import cv2
    return cv2.resize(np.ascontiguousarray(image[::-1, ::-1]), (256, 256),
                      interpolation=cv2.INTER_AREA)


def compose_frame(agentview, wrist, task_name, step, call, gripper, success, zoom=1):
    """[agentview | wrist] side-by-side at native render resolution, with status annotations."""
    import cv2
    a = cv2.resize(agentview, (agentview.shape[1] * zoom, agentview.shape[0] * zoom),
                   interpolation=cv2.INTER_NEAREST)
    w = cv2.resize(wrist, (wrist.shape[1] * zoom, wrist.shape[0] * zoom),
                   interpolation=cv2.INTER_NEAREST)
    canvas = np.concatenate([a, w], axis=1)
    canvas = cv2.copyMakeBorder(canvas, 44, 36, 0, 0, cv2.BORDER_CONSTANT, value=(16, 16, 16))
    title = task_name if len(task_name) <= 72 else task_name[:69] + "..."
    cv2.putText(canvas, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    state_text = f"step {step:3d}  policy_call {call}  gripper {gripper:.2f}"
    color = (96, 224, 96) if success else (224, 224, 224)
    if success:
        state_text += "   SUCCESS"
    cv2.putText(canvas, state_text, (10, canvas.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, "agentview", (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "wrist", (a.shape[1] + 10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 200, 255), 1, cv2.LINE_AA)
    return canvas


def write_video(path, frames, wrist_frames, task_name, grippers, calls, success, zoom=1, fps=15):
    import cv2
    canvas0 = compose_frame(frames[0], wrist_frames[0], task_name, 0, 0, grippers[0], success, zoom)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (canvas0.shape[1], canvas0.shape[0]))
    for i, (f, wf) in enumerate(zip(frames, wrist_frames)):
        writer.write(cv2.cvtColor(
            compose_frame(f, wf, task_name, i, calls[i] if i < len(calls) else calls[-1],
                          grippers[i] if i < len(grippers) else grippers[-1], success, zoom),
            cv2.COLOR_RGB2BGR))
    writer.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"],
                   default="libero_spatial")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--episode-offset", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=220)
    p.add_argument("--execute-steps", type=int, default=24)
    p.add_argument("--horizon", type=int, default=36)
    p.add_argument("--denoising-steps", type=int, choices=[5], default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--url", default="http://127.0.0.1:8008")
    p.add_argument("--live", action="store_true",
                   help="Write a live preview (latest.jpg refreshed every step, "
                        "preview.mp4 refreshed after each policy chunk) while running")
    p.add_argument("--live-dir", default="results/live")
    p.add_argument("--native-view", action="store_true",
                   help="Open a real-time MuJoCo viewer window (requires a display); "
                        "simulation runs at wall-clock 20Hz")
    p.add_argument("--no-video", action="store_true",
                   help="Skip mp4 recording and frame collection entirely (lighter runs)")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if not 1 <= args.execute_steps <= args.horizon or min(args.episodes, args.max_steps) < 1 \
            or args.episode_offset < 0:
        p.error("Invalid action chunk or episode count")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    if args.native_view:
        # This desktop session runs Wayland, so pyGLFW auto-loads its bundled
        # Wayland-only libglfw.so, whose window handling is fragile. The wheel
        # also bundles an X11 build: select it explicitly before glfw is imported.
        import os as _os
        _os.environ["PYGLFW_LIBRARY_VARIANT"] = "x11"
        _os.environ.pop("WAYLAND_DISPLAY", None)

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task)
    import torch
    # Official initial-state files contain NumPy arrays; allowlist them under
    # PyTorch 2.6's restricted loader (same as upstream run_libero.py).
    with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray,
            np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]):
        initial = suite.get_task_init_states(args.task)
    if args.episode_offset + args.episodes > len(initial):
        raise ValueError("Requested episodes exceed available fixed initial states")

    import urllib.request
    with urllib.request.urlopen(args.url + "/health", timeout=60) as resp:
        health = json.loads(resp.read())
    expected = dict(action=CONTRACT, gripper=GRIPPER_CONTRACT, rot6d="column_major")
    if health.get("libero_contract") != expected:
        raise ValueError(f"Policy service contract mismatch: {health.get('libero_contract')}")
    print(f"[health] {json.dumps(health)[:400]}", flush=True)

    env = OffScreenRenderEnv(
        bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
        camera_heights=512, camera_widths=512,
        # robosuite's hard_reset=True rebuilds the whole MjSim on every reset,
        # which would leave the native viewer attached to dead objects (frozen
        # picture). In-place reset keeps the same objects alive for the viewer.
        hard_reset=not args.native_view)
    native_viewer = None
    if args.native_view:
        import mujoco
        import mujoco.viewer
        # robosuite wraps the official bindings; the viewer needs the raw objects.
        native_viewer = mujoco.viewer.launch_passive(env.sim.model._model, env.sim.data._data)
        # Free camera seeded from the policy's agentview viewpoint. A FIXED camera
        # would ignore all mouse interaction; a seeded FREE one starts at the same
        # vantage but supports drag/zoom like the native viewer.
        cam_id = mujoco.mj_name2id(env.sim.model._model, mujoco.mjtObj.mjOBJ_CAMERA, "agentview")
        if cam_id >= 0:
            import math
            try:
                cam = native_viewer.cam
            except AttributeError:
                cam = native_viewer._cam
            model = env.sim.model._model
            pos = model.cam_pos0[cam_id]
            view = -model.cam_mat0[cam_id].reshape(3, 3)[:, 2]
            dist = 0.9
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = pos + view * dist
            cam.distance = dist
            cam.elevation = math.degrees(math.asin(max(-1.0, min(1.0, float(view[2])))))
            cam.azimuth = math.degrees(math.atan2(float(view[0]), -float(view[1])))
    try:
        with output.open("x") as log:
            for episode in range(args.episode_offset, args.episode_offset + args.episodes):
                env.seed(args.seed + episode)
                env.reset()
                obs = env.set_init_state(initial[episode])
                validate_controller(env.robots[0].controller)
                for _ in range(10):
                    obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                    if native_viewer is not None and native_viewer.is_running():
                        native_viewer.sync()
                if native_viewer is not None and native_viewer.is_running():
                    native_viewer.sync()
                started = time.monotonic()
                steps, calls, success = 0, 0, False
                def _gripper(o):
                    return float(np.clip(np.abs(np.asarray(o["robot0_gripper_qpos"])).mean() / 0.04, 0, 1))
                frames = [np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])] if not args.no_video else None
                wrist_frames = [np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])] if not args.no_video else None
                grippers = [_gripper(obs)] if not args.no_video else None
                call_ids = [0] if not args.no_video else None
                if args.live:
                    live_dir = Path(args.live_dir)
                    live_dir.mkdir(parents=True, exist_ok=True)
                    def live_hook(o):
                        import cv2, os as _os
                        frame = compose_frame(
                            np.ascontiguousarray(o["agentview_image"][::-1, ::-1]),
                            np.ascontiguousarray(o["robot0_eye_in_hand_image"][::-1, ::-1]),
                            task.name, len(frames), calls, _gripper(o), False)
                        ok, buf = cv2.imencode(".jpg", frame,
                                               [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                        if ok:
                            tmp = live_dir / "latest.jpg"
                            buf.tofile(str(tmp) + ".tmp")
                            _os.replace(str(tmp) + ".tmp", str(tmp))
                else:
                    live_hook = None
                if args.live:
                    live_hook(obs)
                while steps < args.max_steps and not success:
                    anchor = state_from_observation(obs)
                    image = np.concatenate(
                        [policy_view(obs[key])
                         for key in ["agentview_image", "robot0_eye_in_hand_image"]], axis=1)
                    uas = request_predict(args.url, "/predict", dict(
                        benchmark="libero",
                        state_uas=encode_state(anchor).tolist(),
                        image_png=base64.b64encode(png_bytes(image)).decode(),
                        prompt=task.language,
                        horizon=args.horizon,
                        denoising_steps=args.denoising_steps,
                        seed=args.seed + episode * 100000 + calls,
                    ))
                    calls += 1
                    obs, used, success, done = execute_chunk(
                        env, uas["action_uas"], anchor, obs,
                        min(args.execute_steps, args.max_steps - steps),
                        frames=frames, wrist_frames=wrist_frames, live_hook=live_hook,
                        viewer=native_viewer)
                    if args.live:
                        write_video(live_dir / "preview.mp4", frames, wrist_frames,
                                    task.name, grippers, call_ids, success)
                    if grippers is not None:
                        grippers.extend([_gripper(obs)] * used)
                        call_ids.extend([calls] * used)
                    steps += used
                    print(f"[episode {episode}] call {calls} executed {used} steps "
                          f"(total {steps}) success={success}", flush=True)
                    if done and not success:
                        break
                result = dict(benchmark="libero", suite=args.suite, task=task.name,
                              episode=episode, seed=args.seed + episode,
                              success=success, steps=steps, policy_calls=calls,
                              seconds=time.monotonic() - started,
                              checkpoint=health.get("checkpoint"), horizon=args.horizon,
                              execute_steps=args.execute_steps,
                              action_contract=CONTRACT,
                              action_anchor="chunk_start_state_t",
                              denoising_steps=args.denoising_steps,
                              policy_core=health.get("policy_core"),
                              policy_core_boundary="official Generalist deployment semantics "
                                  "(SimpleWAM one-step video prefill, mutual co-denoise, physical "
                                  "FPS RoPE, official embodiment-prompt conditioning per request) "
                                  "implemented in kairos_rocm")
                if not args.no_video:
                    video_path = output.with_name(f"{output.stem}_ep{episode}.mp4")
                    write_video(video_path, frames, wrist_frames, task.name,
                                grippers, call_ids, success)
                    result["video"] = str(video_path)
                log.write(json.dumps(result) + "\n")
                log.flush()
                print(json.dumps(result), flush=True)
    finally:
        if native_viewer is not None:
            if native_viewer.is_running():
                print("[viewer] run finished; window stays open until you close it",
                      flush=True)
                try:
                    while native_viewer.is_running():
                        native_viewer.sync()
                        time.sleep(1 / 30)
                except Exception:
                    pass  # sim torn down during shutdown
            native_viewer.close()
        env.close()


if __name__ == "__main__":
    main()
