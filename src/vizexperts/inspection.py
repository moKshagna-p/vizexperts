import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Part:
    name: str
    stencil: int
    pixels: int
    bbox: tuple[int, int, int, int] | None
    status: str
    reason: str
    boundary_support: float | None = None
    texture_std: float | None = None
    flat_fraction: float | None = None


@dataclass
class Inspection:
    image: str
    alignment_support: float
    parts: list[Part]
    warnings: list[str]

    def to_dict(self):
        return asdict(self)


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"Expected an 8-bit RGB/RGBA image: {path}")
    return image[:, :, :3]


def read_labels(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8:
        raise ValueError(f"Cannot read 8-bit part mask: {path}")
    if image.ndim == 2:
        return image
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Part mask must contain grayscale IDs or IDs in its red channel")
    if np.any(image[:, :, :2]):
        if np.array_equal(image[:, :, 0], image[:, :, 1]) and np.array_equal(
            image[:, :, 1], image[:, :, 2]
        ):
            return image[:, :, 2]
        raise ValueError("Unsupported colour mask: expected IDs in the red channel")
    return image[:, :, 2]


def load_case(directory: Path):
    mapping_path = directory / "0000.json"
    mapping = json.loads(mapping_path.read_text())
    if not isinstance(mapping, dict) or len(mapping) != 1:
        raise ValueError("Expected one mask entry in 0000.json")
    declared_mask, entries = next(iter(mapping.items()))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Part mapping must contain a nonempty list")
    ids, names = set(), set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError("Each part mapping must be an object")
        value, name = entry.get("StencilValue"), entry.get("Name")
        if type(value) is not int or not 1 <= value <= 255 or value in ids:
            raise ValueError("Part IDs must be unique integers from 1 to 255")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Part names must be unique nonempty strings")
        ids.add(value)
        names.add(name)
    # Inputs use two different names for the same supplied mask; resolve only within this case.
    mask_path = directory / "Mask_00_00.bmp"
    if not isinstance(declared_mask, str) or Path(declared_mask).name != declared_mask:
        raise ValueError("Mask filename must not include a path")
    if (directory / declared_mask).is_file():
        mask_path = directory / declared_mask
    warnings = []
    if mask_path.name != declared_mask:
        warnings.append(f"Mapping names {declared_mask}; using supplied {mask_path.name}.")
    labels = read_labels(mask_path)
    cad = read_image(directory / "FG_00.png")
    if labels.shape != cad.shape[:2]:
        raise ValueError("CAD and mask dimensions must match exactly")
    unknown = set(np.unique(labels).tolist()) - ids - {0}
    if unknown:
        raise ValueError(f"Mask contains unmapped part IDs: {sorted(unknown)}")
    if not np.any(labels):
        raise ValueError("Mask contains no foreground parts")
    return cad, labels, entries, warnings


def largest_region(labels: np.ndarray, stencil: int):
    count, components, stats, _ = cv2.connectedComponentsWithStats(
        (labels == stencil).astype(np.uint8)
    )
    if count == 1:
        return None, None, 0
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, width, height, area = map(int, stats[index])
    return (
        (components[y : y + height, x : x + width] == index).astype(np.uint8),
        (x, y, width, height),
        area,
    )


def edges(gray):
    return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 20, 60)


def alignment_support(labels: np.ndarray, real: np.ndarray) -> float:
    foreground = cv2.morphologyEx(
        (labels > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)
    )
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
    distance = cv2.distanceTransform(255 - edges(gray), cv2.DIST_L2, 5)
    points = contour[:, 0]
    tolerance = max(3.0, min(labels.shape) * 0.006)
    return float(np.mean(distance[points[:, 1], points[:, 0]] <= tolerance))


def part_evidence(real, region, bbox):
    x, y, width, height = bbox
    pad = round(max(width, height) * 0.25)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(real.shape[1], x + width + pad), min(real.shape[0], y + height + pad)
    local = np.zeros((y1 - y0, x1 - x0), np.uint8)
    local[y - y0 : y - y0 + height, x - x0 : x - x0 + width] = region
    gray = cv2.cvtColor(real[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    distance = cv2.distanceTransform(255 - edges(gray), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    boundary = np.zeros_like(local)
    cv2.drawContours(boundary, contours, -1, 1, 1)
    support = float(np.mean(distance[boundary > 0] < max(3, min(width, height) * 0.04)))
    interior_distance = cv2.distanceTransform(local, cv2.DIST_L2, 5)
    interior = interior_distance > 0.4 * interior_distance.max()
    gradient = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))[
        interior
    ]
    return (
        support,
        float(gray[interior].std()),
        float(np.mean(gradient < 2)),
        float(np.percentile(gradient, 90)),
    )


def inspect(directory: Path, real_path: Path) -> Inspection:
    cad, labels, entries, warnings = load_case(directory)
    real = read_image(real_path)
    if real.shape != cad.shape:
        raise ValueError("This prototype requires the supplied CAD/photo canvas dimensions")
    alignment = alignment_support(labels, real)
    # shortcut: supplied images have matching camera poses; add verified registration for new views.
    if alignment < 0.70:
        warnings.append("Casing outline does not align reliably; all visible parts need review.")
    results = []
    for entry in entries:
        stencil, name = entry["StencilValue"], entry["Name"]
        region, bbox, area = largest_region(labels, stencil)
        minimum = max(200, int(labels.size * 0.00002))
        if bbox is None or area < minimum or min(bbox[2:]) < 8:
            reason = (
                "No pixels in this CAD view"
                if bbox is None
                else ("Only a small fragment or mask interpolation noise is visible")
            )
            results.append(Part(name, stencil, area, bbox, "not_observable", reason))
            continue
        if alignment < 0.70:
            results.append(Part(name, stencil, area, bbox, "uncertain", "Alignment failed"))
            continue
        support, std, flat, gradient90 = part_evidence(real, region, bbox)
        # shortcut: heuristic evidence thresholds, calibrate on labelled captures before production.
        if support >= 0.65 or (support >= 0.30 and (std > 8 or gradient90 > 30) and flat < 0.72):
            status = "present"
        elif support < 0.20 or (std < 5 and gradient90 < 20) or (flat > 0.75 and support < 0.60):
            status = "missing"
        else:
            status = "uncertain"
        reasons = {
            "present": "Expected boundary and/or local surface evidence is visible",
            "missing": "Expected part lacks boundary or surface evidence; check the highlighted region",
            "uncertain": "Boundary and surface evidence disagree; visual review required",
        }
        results.append(Part(name, stencil, area, bbox, status, reasons[status], support, std, flat))
    warnings.append(
        "Missing means absent at the expected location; displacement or occlusion can give the same result. "
        "Scores are heuristic evidence, not calibrated probabilities."
    )
    return Inspection(real_path.name, alignment, results, warnings)
