"""Generate redistributable synthetic inputs for the hosted inspection demo."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    labels = np.zeros((640, 800), np.uint8)
    labels[80:560, 80:720] = 1
    image = np.full((640, 800, 3), 35, np.uint8)
    image[labels == 1] = 110
    texture = np.random.default_rng(42).integers(-5, 6, image.shape[:2])
    image[labels == 1] = (110 + texture[labels == 1, None]).astype(np.uint8)
    entries = [{"Name": "Casing", "StencilValue": 1}]
    for identity, (x, y) in enumerate(((180, 220), (620, 220), (180, 420), (620, 420)), 2):
        angles = np.arange(6) * np.pi / 3
        polygon = np.rint(np.c_[x + 38 * np.cos(angles), y + 38 * np.sin(angles)]).astype(np.int32)
        cv2.fillPoly(labels, [polygon], identity)
        cv2.fillPoly(image, [polygon], (55, 165, 65))
        cv2.circle(image, (x, y), 10, (65, 65, 65), -1)
        entries.append({"Name": f"Mounting nut {identity - 1}", "StencilValue": identity})
    entries.append({"Name": "Hidden rear fastener", "StencilValue": 6})
    for text, y in (("GENERATED DEMO", 140), ("ASSEMBLY 01", 520)):
        cv2.putText(image, text, (220, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (35, 35, 35), 2)
    missing = image.copy()
    missing[np.isin(labels, (2, 5))] = 110
    images = {
        "labels.png": labels,
        "FG_00.png": image,
        "BG_00.png": image,
        "BG_01_Missing_two_nuts.png": missing,
        "BG_02_Dim_lighting.png": (image.astype(np.float32) * 0.55).astype(np.uint8),
        "BG_03_Alignment_review.png": np.full_like(image, 100),
    }
    for name, pixels in images.items():
        if not cv2.imwrite(str(directory / name), pixels):
            raise OSError(f"Cannot write demo input: {directory / name}")
    (directory / "0000.json").write_text(json.dumps({"labels.png": entries}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo/assembly"))
    generate(parser.parse_args().output)


if __name__ == "__main__":
    main()
