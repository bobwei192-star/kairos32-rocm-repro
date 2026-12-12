"""LIBERO environment smoke test: build libero_spatial task 0, reset, warm-up steps."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/aaa/kairos32-rocm-repro/upstream/kairos32-official/tools/closed_loop_benchmarks")
sys.path.insert(0, "/home/aaa/kairos32-rocm-repro/upstream/kairos32-official")

import numpy as np

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_spatial"]()
task = suite.get_task(0)
print("task:", task.name, "| language:", task.language)
env = OffScreenRenderEnv(
    bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
    camera_heights=256, camera_widths=256)
env.seed(0)
obs = env.reset()
import torch
with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray,
        np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]):
    init = suite.get_task_init_states(0)
obs = env.set_init_state(init[0])
for i in range(10):
    obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
img = obs["agentview_image"][::-1, ::-1]
wrist = obs["robot0_eye_in_hand_image"][::-1, ::-1]
print("agentview", img.shape, "mean", float(img.mean()))
print("wrist", wrist.shape, "mean", float(wrist.mean()))
print("success:", env.check_success(), "done:", done)
env.close()
print("SMOKE-OK")
