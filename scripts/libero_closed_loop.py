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


def execute_chunk(env, predictions, anchor, observation, step_limit):
    predictions = np.asarray(predictions)
    if predictions.ndim != 2 or predictions.shape[1] != 256 or not len(predictions):
        raise ValueError("Expected a nonempty LIBERO UAS action chunk [T,256]")
    if not 1 <= step_limit <= len(predictions):
        raise ValueError("Execution limit must fit the predicted action chunk")
    success, done, used = False, False, 0
    for prediction in predictions[:step_limit]:
        current = state_from_observation(observation)
        command = decode_action(prediction, anchor, current)
        observation, _, done, _ = env.step(command.tolist())
        used += 1
        success = bool(env.check_success())
        if success or done:
            break
    return observation, used, success, bool(done)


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
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if not 1 <= args.execute_steps <= args.horizon or min(args.episodes, args.max_steps) < 1 \
            or args.episode_offset < 0:
        p.error("Invalid action chunk or episode count")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task)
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
        camera_heights=256, camera_widths=256)
    try:
        with output.open("x") as log:
            for episode in range(args.episode_offset, args.episode_offset + args.episodes):
                env.seed(args.seed + episode)
                env.reset()
                obs = env.set_init_state(initial[episode])
                validate_controller(env.robots[0].controller)
                for _ in range(10):
                    obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                started = time.monotonic()
                steps, calls, success = 0, 0, False
                while steps < args.max_steps and not success:
                    anchor = state_from_observation(obs)
                    image = np.concatenate(
                        [np.ascontiguousarray(obs[key][::-1, ::-1])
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
                        min(args.execute_steps, args.max_steps - steps))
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
                                  "(SimpleWAM, mutual co-denoise, physical FPS RoPE, embodiment "
                                  "prompt prefix) are NOT implemented; legacy action RoPE used")
                log.write(json.dumps(result) + "\n")
                log.flush()
                print(json.dumps(result), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
