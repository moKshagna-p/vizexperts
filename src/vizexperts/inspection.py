import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .appearance import reference_colour_support
from .features import UnmappedFeature, detect_unmapped_features
from .registration import estimate_transform, normalize_lighting

MAX_IMAGE_SIDE = 32766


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
    cad_to_image: list[list[float]] | None = None
    registration_inliers: int = 0
    registration_method: str = "unregistered"
    unmapped_features: list[UnmappedFeature] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"Expected an 8-bit RGB/RGBA image: {path}")
    if min(image.shape[:2]) < 32 or image.shape[0] * image.shape[1] > 25_000_000:
        raise ValueError("Use a photo at least 32 pixels per side and at most 25 megapixels")
    if max(image.shape[:2]) > MAX_IMAGE_SIDE:
        raise ValueError(f"Image sides must be at most {MAX_IMAGE_SIDE} pixels")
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


def case_file(directory: Path, suffix: str, legacy: str) -> Path:
    candidates = sorted(directory.glob(f"*{suffix}"))
    if (directory / legacy).is_file():
        candidates.append(directory / legacy)
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one {suffix} or {legacy} file")
    return candidates[0]


def load_case(directory: Path):
    mapping_path = case_file(directory, "_PartNamesToPixelMap.json", "0000.json")
    try:
        mapping = json.loads(mapping_path.read_text(encoding="utf-8-sig"))
    except RecursionError as error:
        raise ValueError("Part mapping JSON is nested too deeply") from error
    if not isinstance(mapping, dict) or len(mapping) != 1:
        raise ValueError("Expected one mask entry in the part mapping JSON")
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
    if (
        not isinstance(declared_mask, str)
        or not declared_mask
        or declared_mask in {".", ".."}
        or any(character in declared_mask for character in "/\\\x00")
    ):
        raise ValueError("Mask filename must not include a path")
    if list(directory.glob("*_Mask.png")) or (directory / "Mask_00_00.bmp").is_file():
        mask_path = case_file(directory, "_Mask.png", "Mask_00_00.bmp")
    else:
        mask_path = directory / declared_mask
    warnings = []
    if mask_path.name != declared_mask:
        warnings.append(f"Mapping names {declared_mask}; using supplied {mask_path.name}.")
    labels = read_labels(mask_path)
    cad = read_image(case_file(directory, "_CAD.png", "FG_00.png"))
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


def silhouette_support(labels: np.ndarray, real: np.ndarray) -> float:
    """Reject dense background edges that agree with every possible CAD outline."""
    scale = min(1.0, 1000 / max(labels.shape))
    size = (round(labels.shape[1] * scale), round(labels.shape[0] * scale))
    foreground = cv2.resize((labels > 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    expected = np.zeros(foreground.shape, np.uint8)
    cv2.drawContours(expected, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    gray = cv2.cvtColor(cv2.resize(real, size), cv2.COLOR_BGR2GRAY)
    closed = cv2.morphologyEx(edges(gray), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best = 0.0
    expected_area = np.count_nonzero(expected)
    for contour in contours:
        if not 0.5 * expected_area < cv2.contourArea(contour) < 1.4 * expected_area:
            continue
        observed = np.zeros_like(expected)
        cv2.drawContours(observed, [contour], -1, 1, -1)
        best = max(
            best, np.count_nonzero(observed & expected) / np.count_nonzero(observed | expected)
        )
    return float(best)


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
    gradient90 = float(np.percentile(gradient, 90))
    # Relative flatness tolerates interpolation and exposure quantization in otherwise flat regions.
    flat_threshold = max(2, gradient90 * 0.20)
    return (
        support,
        float(gray[interior].std()),
        float(np.mean(gradient < flat_threshold)),
        gradient90,
    )


def classify_part(reference, real, region, bbox, cad=None):
    """Combine geometry with informative normal-reference appearance evidence."""
    support, std, flat, gradient90 = part_evidence(real, region, bbox)
    _, _, width, height = bbox
    colour = (
        reference_colour_support(reference, real, region, bbox, cad)
        if reference is not None
        else None
    )
    if colour is not None:
        status = "present" if colour >= 0.85 else "missing" if colour <= 0.65 else "uncertain"
        reason = (
            f"Localized reference-colour support: {colour:.2f}. "
            "Colour loss can also indicate occlusion or a wrong-colour component."
        )
        return status, reason, support, std, flat
    # shortcut: heuristic evidence thresholds, calibrate on labelled captures before production.
    if support >= 0.65 or (support >= 0.30 and (std > 8 or gradient90 > 30) and flat < 0.72):
        status = "present"
    elif support < 0.20 or (std < 5 and gradient90 < 20) or (flat > 0.75 and support < 0.60):
        status = "missing"
    else:
        status = "uncertain"
    if status == "missing" and min(width, height) / max(width, height) < 0.35:
        status = "uncertain"
    if reference is not None and status == "present" and (support < 0.65 or flat > 0.75):
        _, reference_std, reference_flat, _ = part_evidence(reference, region, bbox)
        # A remaining seat or rim cannot establish presence when surface detail has disappeared.
        if (support < 0.65 and std < reference_std * 0.60) or (
            flat > 0.75 and flat > reference_flat + 0.15
        ):
            status = "uncertain"
    reasons = {
        "present": "Expected boundary and/or local surface evidence is visible",
        "missing": "Expected part lacks boundary or surface evidence; check the highlighted region",
        "uncertain": "Boundary and surface evidence disagree; visual review required",
    }
    return status, reasons[status], support, std, flat


def inspect(directory: Path, real_path: Path) -> Inspection:
    cad, labels, entries, warnings = load_case(directory)
    real = read_image(real_path)
    reference_path = directory / "BG_00.png"
    reference = (
        read_image(reference_path)
        if reference_path.is_file() and reference_path.resolve() != real_path.resolve()
        else None
    )
    transform, inliers, method = None, 0, "unregistered"
    aligned, valid = np.zeros_like(cad), np.zeros(labels.shape, bool)
    if (
        reference is not None
        and reference.shape == cad.shape
        and alignment_support(labels, reference) >= 0.70
    ):
        if real.shape == reference.shape and np.array_equal(real, reference):
            transform = np.eye(3)
            method = "reference photo"
        else:
            transform, inliers = estimate_transform(reference, real, labels)
            if transform is not None:
                method = "SIFT homography" if inliers else "foreground edge agreement"
    elif reference is None:
        if real.shape == cad.shape and alignment_support(labels, real) >= 0.70:
            transform, method = np.eye(3), "CAD outline agreement"
        else:
            transform, inliers = estimate_transform(cad, real, labels)
            if transform is not None:
                method = "CAD-to-photo SIFT homography" if inliers else "CAD edge agreement"
        warnings.append(
            "Four-file inspection uses CAD geometry, not a healthy real reference. "
            "CAD render colours are not evidence of the physical part's colour."
        )
    if transform is not None:
        inverse = np.linalg.inv(transform)
        aligned = cv2.warpPerspective(real, inverse, labels.shape[::-1])
        valid = (
            cv2.warpPerspective(
                np.ones(real.shape[:2], np.uint8),
                inverse,
                labels.shape[::-1],
                flags=cv2.INTER_NEAREST,
            )
            > 0
        )
        normalized = (
            normalize_lighting(reference, aligned, labels, valid)
            if reference is not None
            else aligned
        )
        alignment = alignment_support(labels, normalized)
        # shortcut: silhouette thresholds assume comparable CAD/camera views; use calibrated pose for new views.
        if reference is None and silhouette_support(labels, normalized) < 0.60:
            alignment = 0.0
    else:
        normalized, alignment = aligned, 0.0
    if alignment < 0.70:
        transform = None
        method = "unregistered"
        warnings.append(
            "No verified CAD/reference-to-photo registration; visible parts need review."
        )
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
        x, y, width, height = bbox
        visible = valid[y : y + height, x : x + width][region > 0]
        raw = cv2.cvtColor(aligned[y : y + height, x : x + width], cv2.COLOR_BGR2GRAY)[region > 0]
        if visible.mean() < 0.98 or np.mean((raw <= 3) | (raw >= 252)) > 0.40:
            results.append(
                Part(
                    name,
                    stencil,
                    area,
                    bbox,
                    "uncertain",
                    "Region is cropped or exposure has lost image detail",
                )
            )
            continue
        status, reason, support, std, flat = classify_part(reference, normalized, region, bbox, cad)
        results.append(Part(name, stencil, area, bbox, status, reason, support, std, flat))
    warnings.append(
        "Missing means absent at the expected location; displacement or occlusion can give the same result. "
        "Scores are heuristic evidence, not calibrated probabilities."
    )
    warnings.append(
        "Registration assumes the reference CAD view remains geometrically comparable. A homography cannot recover newly visible 3D surfaces."
    )
    unmapped = (
        detect_unmapped_features(cad, normalized, labels, results, valid)
        if transform is not None
        else []
    )
    if unmapped:
        warnings.append(
            "Unmapped feature markers indicate visible differences without CAD part identities; they are not confirmed extra or defective parts."
        )
    return Inspection(
        real_path.name,
        alignment,
        results,
        warnings,
        transform.tolist() if transform is not None else None,
        inliers,
        method,
        unmapped,
    )
