"""Deterministic image stress tests; these are not new 3D camera captures."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .inspection import inspect, read_image, read_labels

PROFILES = {
    "original": "development",
    "dark": "development",
    "rotate_12": "development",
    "perspective": "development",
    "bright": "validation",
    "gamma": "validation",
    "shadow": "validation",
    "colour_cast": "validation",
    "rotate_minus_17": "validation",
    "combined": "validation",
    "rotate_7_dim": "confirmation",
    "perspective_reverse": "confirmation",
    "soft_shadow": "confirmation",
}


def perturb(image, labels, profile):
    height, width = image.shape[:2]
    transform = np.eye(3)
    if profile.startswith("rotate"):
        x, y, w, h = cv2.boundingRect((labels > 0).astype(np.uint8))
        angle, scale = {
            "rotate_12": (12, 0.88),
            "rotate_minus_17": (-17, 0.82),
            "rotate_7_dim": (7, 0.92),
        }[profile]
        transform[:2] = cv2.getRotationMatrix2D((x + w / 2, y + h / 2), angle, scale)
    elif profile in {"perspective", "combined", "perspective_reverse"}:
        source = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        target = np.float32([[0.04, 0.03], [0.96, 0.08], [0.93, 0.96], [0.07, 0.92]])
        if profile == "combined":
            target = np.float32([[0.10, 0.02], [0.91, 0.11], [0.98, 0.90], [0.02, 0.98]])
        elif profile == "perspective_reverse":
            target = np.float32([[0.02, 0.10], [0.95, 0.02], [0.90, 0.97], [0.08, 0.94]])
        target *= np.float32([width - 1, height - 1])
        transform = cv2.getPerspectiveTransform(source, target)
    result = cv2.warpPerspective(image, transform, (width, height), borderValue=(35, 35, 35))
    values = result.astype(np.float32) / 255
    if profile == "dark":
        values *= 0.45
    elif profile == "bright":
        values *= 1.7
    elif profile in {"gamma", "combined"}:
        values **= 1.9 if profile == "gamma" else 1.6
    elif profile == "colour_cast":
        values *= np.float32([1.25, 0.80, 1.08])
    elif profile == "rotate_7_dim":
        values **= 1.35
        values *= np.float32([0.74, 0.80, 0.86])
    if profile in {"shadow", "combined"}:
        values *= np.linspace(0.35, 1.05, width, dtype=np.float32)[None, :, None]
    elif profile == "soft_shadow":
        values *= np.linspace(1.05, 0.60, width, dtype=np.float32)[None, :, None]
    np.clip(values, 0, 1, out=values)
    values *= 255
    return values.astype(np.uint8), transform


def examples(root):
    visible = [2, 6, 7, 8, 9, 10, 16, 22, 23, 24, 25, 26, 27, 32]
    for name, missing in [
        ("BG_00.png", set()),
        ("BG_00_TestImage.png", {10, 24}),
        ("BG_00_TestImage2.png", set()),
        ("BG_00_TestImage3.png", {25}),
    ]:
        yield root, root / name, {v: "missing" if v in missing else "present" for v in visible}
    case = root / "TestCase2"
    yield (
        case,
        case / "BG_00.png",
        {v: "missing" if v in {30, 31} else "present" for v in [2, 15, 19, 28, 29, 30, 31, 32]},
    )


def summarize(trials):
    counts = Counter()
    for trial in trials:
        for part in trial["parts"]:
            truth, predicted = part["expected"], part["predicted"]
            counts["total"] += 1
            counts["correct"] += truth == predicted
            counts["decided"] += predicted in {"present", "missing"}
            counts["missing_total"] += truth == "missing"
            counts["missing_found"] += truth == predicted == "missing"
            counts["false_missing"] += truth == "present" and predicted == "missing"
            counts["false_present"] += truth == "missing" and predicted == "present"
            counts["review"] += predicted == "uncertain"
    return dict(counts)


def run_suite(root, destination, inspector=inspect, split=None):
    destination.mkdir(parents=True, exist_ok=True)
    trials = []
    with tempfile.TemporaryDirectory(prefix="stress-", dir=destination) as scratch:
        for case, photo, expected in examples(root):
            original = read_image(photo)
            labels = read_labels(case / "Mask_00_00.bmp")
            for profile, group in PROFILES.items():
                if split is not None and split != group:
                    continue
                image, transform = perturb(original, labels, profile)
                query = Path(scratch) / f"{profile}.png"
                if not cv2.imwrite(str(query), image):
                    raise OSError(f"Cannot write stress-test image: {query}")
                error = None
                try:
                    result = inspector(case, query)
                    statuses = {part.stencil: part.status for part in result.parts}
                except ValueError as failure:
                    error, statuses = str(failure), {}
                trial = {
                    "case": str(case),
                    "image": photo.name,
                    "profile": profile,
                    "split": group,
                    "error": error,
                    "transform": transform.tolist(),
                    "parts": [
                        {"id": v, "expected": status, "predicted": statuses.get(v, "uncertain")}
                        for v, status in expected.items()
                    ],
                }
                trials.append(trial)
                print(case.name, photo.name, profile, summarize([trial]), flush=True)
    report = {
        "scope": "Synthetic 2D transformations of the five supplied photos; not independent camera captures.",
        "detector_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in (
                "inspection.py",
                "appearance.py",
                "registration.py",
                "features.py",
                "benchmark.py",
            )
        },
        "summary": summarize(trials),
        "splits": {
            group: summarize([t for t in trials if t["split"] == group])
            for group in ("development", "validation", "confirmation")
        },
        "trials": trials,
    }
    (destination / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/stress"))
    parser.add_argument("--split", choices=["development", "validation", "confirmation"])
    args = parser.parse_args()
    report = run_suite(args.directory, args.output, split=args.split)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
