"""Load the official Kairos 3.2 checkpoint into meta-initialized DiTs."""
import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open

from kairos_rocm.model import ActionDiT, VideoDiT

PREFIXES = ("pipe.dit.video_dit.", "pipe.dit.action_dit.")


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[VideoDiT, ActionDiT]:
    with torch.device("meta"):
        video = VideoDiT()
        action = ActionDiT()
    modules = {
        "pipe.dit.video_dit.": video,
        "pipe.dit.action_dit.": action,
    }
    state = {name: {} for name in modules}
    with safe_open(str(path), framework="pt", device=device) as reader:
        metadata = reader.metadata() or {}
        count = 0
        for key in reader.keys():
            matched = False
            for prefix, module in modules.items():
                if key.startswith(prefix):
                    state[prefix][key[len(prefix):]] = reader.get_tensor(key)
                    matched = True
                    count += 1
                    break
            if not matched:
                raise KeyError(f"checkpoint key outside DiT prefixes: {key}")
    print(f"loaded {count} tensors; metadata={metadata}")
    video.load_state_dict(state[PREFIXES[0]], assign=True)
    action.load_state_dict(state[PREFIXES[1]], assign=True)
    return video, action


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    video, action = load_checkpoint(args.checkpoint, args.device)
    elapsed = time.perf_counter() - start
    parameters = sum(p.numel() for p in video.parameters()) + sum(p.numel() for p in action.parameters())
    report = {
        "checkpoint": str(args.checkpoint),
        "device": args.device,
        "load_seconds": elapsed,
        "parameters": parameters,
        "video_tensors": len(video.state_dict()),
        "action_tensors": len(action.state_dict()),
    }
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
