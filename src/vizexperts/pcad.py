"""Router-only PCAD benchmark using component STL masks and normal-reference calibration.

Run: uv run python -m vizexperts.pcad data/pcad-router --split heldout
Requires the selected public photos/renders, five named STLs, and manifest.json.
This adapter verifies photo registration, but does not use the original app's
whole-casing outline gate. Camera fitting is approximate, not metrology.
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import cv2
import numpy as np

from .inspection import classify_part, largest_region, part_evidence, read_image
from .registration import estimate_transform, normalize_lighting

PARTS = {
    1: "connector_bottom_left",
    2: "connector_bottom_right",
    4: "connector_top_left",
    5: "connector_top_right",
}
# Manually annotated broad-face and front-face corners in the supplied CAD renders.
CORNERS = {
    0: [[251, 162], [535, 161], [237, 409], [560, 408], [244, 495], [558, 496]],
    72: [[250, 155], [533, 153], [232, 451], [559, 448], [245, 511], [550, 509]],
    144: [[247, 163], [536, 160], [235, 494], [558, 490], [251, 530], [546, 528]],
    216: [[244, 178], [540, 168], [247, 526], [564, 514], [263, 551], [552, 537]],
}
XYZ = np.float64(
    [[4.51, 0, 0], [4.51, 0, 11.99], [4.51, 13, 0], [4.51, 13, 11.99], [0, 13, 0], [0, 13, 11.99]]
)


def read_stl(path):
    if path.stat().st_size > 10_000_084:
        raise ValueError(f"STL exceeds the supported triangle budget: {path}")
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"Truncated binary STL: {path}")
    count = struct.unpack_from("<I", data, 80)[0]
    if count == 0 or count > 200_000 or len(data) != 84 + count * 50:
        raise ValueError(f"Invalid binary STL triangle count: {path}")
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    triangles = np.frombuffer(data, dtype=dtype, offset=84)["vertices"].astype(np.float64) / 100
    if not np.isfinite(triangles).all():
        raise ValueError(f"Nonfinite STL coordinates: {path}")
    return triangles


def camera(points, angle):
    equations = []
    for point, (u, v) in zip(np.c_[XYZ, np.ones(6)], points):
        equations.extend([np.r_[point, [0] * 4, -u * point], np.r_[[0] * 4, point, -v * point]])
    _, _, vectors = np.linalg.svd(np.array(equations))
    matrix = vectors[-1].reshape(3, 4)
    matrix *= np.sign(np.median(np.c_[XYZ, np.ones(6)] @ matrix[2]))
    radians = np.deg2rad(angle)
    rotation = np.eye(4)
    rotation[1:3, 1:3] = [[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]]
    shift = np.eye(4)
    shift[:3, 3] = [0, 6.8, 6.4825]
    return matrix @ shift @ rotation @ np.linalg.inv(shift)


def rasterize(triangles, identities, matrix):
    projected = np.c_[triangles.reshape(-1, 3), np.ones(triangles.size // 3)] @ matrix.T
    depth = projected[:, 2].reshape(-1, 3)
    if not np.isfinite(projected).all() or np.any(depth <= 0):
        raise ValueError("CAD projection is not in front of the camera")
    pixels = (projected[:, :2] / projected[:, 2:]).reshape(-1, 3, 2)
    if np.abs(pixels).max() > 100_000:
        raise ValueError("CAD projection is outside the supported field of view")
    labels = np.zeros((800, 800), np.uint8)
    # shortcut: triangle depth sorting approximates visibility; use a z-buffer for intersecting geometry.
    for index in np.argsort(-depth.mean(axis=1)):
        cv2.fillConvexPoly(labels, np.rint(pixels[index]).astype(np.int32), int(identities[index]))
    return labels


def prepare(root):
    meshes, identities = [], []
    for identity, name in {**PARTS, 3: "body"}.items():
        mesh = read_stl(root / "cad" / f"2700642_{name}.stl")
        meshes.append(mesh)
        identities.extend([identity] * len(mesh))
    triangles = np.concatenate(meshes)
    records = []
    for base, corners in CORNERS.items():
        for delta in (0, 6, 60, 66):
            frame = base + delta
            labels = rasterize(triangles, identities, camera(corners, -delta * 5))
            reference = read_image(root / "train/good" / f"{frame:03}.png")
            if reference.shape != (800, 800, 3):
                raise ValueError("PCAD Router calibration requires the supplied 800x800 crops")
            source = np.isin(labels, list(PARTS)).astype(np.uint8)
            hsv = cv2.cvtColor(reference, cv2.COLOR_BGR2HSV)
            target = (
                (hsv[:, :, 0] > 32)
                & (hsv[:, :, 0] < 90)
                & (hsv[:, :, 1] > 45)
                & (hsv[:, :, 2] > 35)
            ).astype(np.uint8)
            target &= cv2.dilate(source, np.ones((71, 71), np.uint8))
            affine = np.eye(2, 3, dtype=np.float32)
            try:
                correlation, affine = cv2.findTransformECC(
                    cv2.GaussianBlur(source.astype(np.float32), (7, 7), 0),
                    cv2.GaussianBlur(target.astype(np.float32), (7, 7), 0),
                    affine,
                    cv2.MOTION_AFFINE,
                    (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-5),
                    None,
                    5,
                )
            except cv2.error as error:
                raise ValueError(
                    f"Normal-reference CAD calibration failed for frame {frame}"
                ) from error
            if (
                correlation < 0.90
                or not np.isfinite(affine).all()
                or not 0.5 < np.linalg.det(affine[:, :2]) < 2
            ):
                raise ValueError(f"Insufficient normal-reference CAD calibration for frame {frame}")
            labels = cv2.warpAffine(labels, affine, (800, 800), flags=cv2.INTER_NEAREST)
            destination = root / "projected" / f"{frame:03}"
            destination.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination / "labels.png"), labels):
                raise OSError(f"Cannot write CAD masks: {destination}")
            records.append({"frame": frame, "affine": affine.tolist(), "correlation": correlation})
    (root / "projection-calibration.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


def baseline(reference, query, region, bbox):
    """Frozen pre-PCAD part decision policy, for comparison only."""
    support, std, flat, gradient = part_evidence(query, region, bbox)
    if support >= 0.65 or (support >= 0.30 and (std > 8 or gradient > 30) and flat < 0.72):
        result = "present"
    elif support < 0.20 or (std < 5 and gradient < 20) or (flat > 0.75 and support < 0.60):
        result = "missing"
    else:
        result = "uncertain"
    if result == "missing" and min(bbox[2:]) / max(bbox[2:]) < 0.35:
        result = "uncertain"
    if (
        result == "present"
        and support < 0.65
        and std < part_evidence(reference, region, bbox)[1] * 0.60
    ):
        result = "uncertain"
    return result


def summary(rows, key):
    parts = [part for row in rows for part in row["parts"]]
    return {
        "images": len(rows),
        "registered_images": sum(row["registered"] for row in rows),
        "parts": len(parts),
        "correct": sum(p["expected"] == p[key] for p in parts),
        "missing_total": sum(p["expected"] == "missing" for p in parts),
        "missing_found": sum(p["expected"] == p[key] == "missing" for p in parts),
        "false_missing": sum(p["expected"] == "present" and p[key] == "missing" for p in parts),
        "false_present": sum(p["expected"] == "missing" and p[key] == "present" for p in parts),
        "review": sum(p[key] == "uncertain" for p in parts),
    }


def evaluate(root, split):
    rows = []
    calibration = {
        row["frame"]: row for row in json.loads((root / "projection-calibration.json").read_text())
    }
    frames = [
        base + delta
        for base in CORNERS
        for delta in ((0, 60) if split == "development" else (6, 66))
    ]
    # File labels are consumed only by scoring, never by registration or classification.
    for frame in frames:
        jobs = [
            (
                root
                / "test"
                / name.replace("connector_", "defect-").replace("_", "-")
                / f"{frame:03}.png",
                identity,
            )
            for identity, name in PARTS.items()
        ]
        jobs.append((root / "train/good" / f"{frame + 1:03}.png", None))
        reference = read_image(root / "train/good" / f"{frame:03}.png")
        labels = cv2.imread(
            str(root / "projected" / f"{frame:03}" / "labels.png"), cv2.IMREAD_GRAYSCALE
        )
        if labels is None or labels.shape != (800, 800) or reference.shape[:2] != labels.shape:
            raise ValueError(f"Invalid prepared CAD input at frame {frame}")
        cad = cv2.warpAffine(
            read_image(root / "renders" / f"{frame:03}.png"),
            np.float32(calibration[frame]["affine"]),
            (800, 800),
        )
        for path, missing in jobs:
            if not path.is_file():
                raise ValueError(f"Required evaluation image is missing: {path}")
            query = read_image(path)
            if query.shape != reference.shape:
                raise ValueError(f"PCAD photo and reference dimensions differ: {path}")
            transform, inliers = estimate_transform(reference, query, labels)
            if transform is not None:
                query = cv2.warpPerspective(query, np.linalg.inv(transform), (800, 800))
                valid = (
                    cv2.warpPerspective(
                        np.ones((800, 800), np.uint8),
                        np.linalg.inv(transform),
                        (800, 800),
                        flags=cv2.INTER_NEAREST,
                    )
                    > 0
                )
                query = normalize_lighting(reference, query, labels, valid)
            parts = []
            for identity, name in PARTS.items():
                region, bbox, area = largest_region(labels, identity)
                old = new = "uncertain"
                reason = "No verified registration or insufficient projected CAD area"
                if transform is not None and area >= 200:
                    old = baseline(reference, query, region, bbox)
                    new, reason, *_ = classify_part(reference, query, region, bbox, cad)
                parts.append(
                    {
                        "id": identity,
                        "name": name,
                        "bbox": bbox,
                        "expected": "missing" if identity == missing else "present",
                        "baseline": old,
                        "predicted": new,
                        "reason": reason,
                    }
                )
            rows.append(
                {
                    "frame": frame,
                    "image": str(path.relative_to(root)),
                    "registered": transform is not None,
                    "inliers": inliers,
                    "transform": transform.tolist() if transform is not None else None,
                    "parts": parts,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--split", choices=["development", "heldout"], default="heldout")
    parser.add_argument("--output", type=Path, default=Path("outputs/pcad-router"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    calibration = prepare(args.directory)
    rows = evaluate(args.directory, args.split)
    result = {
        "dataset": "PCAD Router 2700642",
        "source": "https://github.com/tmdt-buw/pcad-dataset",
        "split": args.split,
        "scope": "Front-facing subset with normal-reference camera calibration. Shared part classifier and real-photo SIFT registration; original app whole-casing outline gate is not evaluated. No ground-truth mask used as detector input. Not arbitrary-pose validation.",
        "baseline": summary(rows, "baseline"),
        "improved": summary(rows, "predicted"),
        "calibration": calibration,
        "detector_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__).with_name("inspection.py"),
                Path(__file__).with_name("appearance.py"),
            ]
        },
        "trials": rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"comparison-{args.split}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"baseline": result["baseline"], "improved": result["improved"]}, indent=2))


if __name__ == "__main__":
    main()
