"""Single-request smoke test of the policy server /predict endpoint."""
import base64
import io
import json
import time
import urllib.request

import numpy as np
from PIL import Image

rng = np.random.default_rng(0)
image = (rng.integers(0, 255, (256, 512, 3), dtype=np.uint8))
buf = io.BytesIO()
Image.fromarray(image).save(buf, format="PNG")
state = np.zeros(256, dtype=np.float32)
state[14:17] = (0.4, 0.0, 0.95)
state[17], state[18], state[19] = 1.0, 0.0, 0.0
state[20], state[21], state[22] = 0.0, 1.0, 0.0
state[32] = 1.0
payload = {
    "benchmark": "libero",
    "state_uas": state.tolist(),
    "image_png": base64.b64encode(buf.getvalue()).decode(),
    "prompt": "put the black bowl on the stove",
    "horizon": 36,
    "denoising_steps": 5,
    "seed": 0,
}
t0 = time.time()
req = urllib.request.Request("http://127.0.0.1:8008/predict", data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=900) as resp:
    out = json.loads(resp.read())
el = time.time() - t0
uas = np.asarray(out["action_uas"])
print(f"predict {el:.1f}s | action_uas {uas.shape} finite={np.isfinite(uas).all()} "
      f"absmax={np.abs(uas).max():.3f} mean={uas.mean():.4f}")
print("slots:", out["action_slots"])
assert uas.shape == (36, 256) and np.isfinite(uas).all()
print("PREDICT-SMOKE-OK")
