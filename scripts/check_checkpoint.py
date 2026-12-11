"""Compare checkpoint keys/shapes to the implementation without loading weights."""
import argparse
import json
from pathlib import Path

import torch

from kairos_rocm import ActionDiT, VideoDiT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("header", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.header.read_text())
    header = raw.get("weights", raw)
    with torch.device("meta"):
        video = VideoDiT()
        action = ActionDiT()
    expected = {}
    for prefix, module in (("pipe.dit.video_dit.", video), ("pipe.dit.action_dit.", action)):
        expected.update({prefix + key: tuple(value.shape) for key, value in module.state_dict().items()})
    actual = {key: tuple(value["shape"]) for key, value in header.items() if key != "__metadata__"}
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    mismatched = sorted(key for key in set(expected) & set(actual) if expected[key] != actual[key])
    report = {
        "expected_tensors": len(expected),
        "checkpoint_tensors": len(actual),
        "expected_parameters": sum(p.numel() for p in video.parameters()) + sum(p.numel() for p in action.parameters()),
        "checkpoint_parameters": sum(__import__("math").prod(shape) for shape in actual.values()),
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatches": mismatched,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.report:
        args.report.write_text(text + "\n")
    if missing or unexpected or mismatched:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
