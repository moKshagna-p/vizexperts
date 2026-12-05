"""Review visible surface features that have no individual CAD part region."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class UnmappedFeature:
    tag: str
    bbox: tuple[int, int, int, int]
    status: str = "review"
    reason: str = "Visible feature has no matching CAD part region; identity requires review"


def detect_unmapped_features(cad, photo, labels, parts, valid):
    scale = min(1.0, 1500 / max(labels.shape))
    size = (round(labels.shape[1] * scale), round(labels.shape[0] * scale))
    working_labels = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
    surface = np.zeros(working_labels.shape, np.uint8)
    excluded = np.zeros_like(surface)
    for part in parts:
        if part.pixels > labels.size * 0.02:
            surface[working_labels == part.stencil] = 255
        elif part.bbox is not None and part.status != "not_observable":
            x, y, width, height = part.bbox
            x0, y0 = (
                max(0, round((x - width * 0.3) * scale)),
                max(0, round((y - height * 0.3) * scale)),
            )
            x1, y1 = (
                min(size[0], round((x + width * 1.3) * scale)),
                min(size[1], round((y + height * 1.3) * scale)),
            )
            excluded[y0:y1, x0:x1] = 255
    clearance = cv2.distanceTransform(surface, cv2.DIST_L2, 5)
    inside = cv2.erode(surface, np.ones((13, 13), np.uint8)) > 0
    inside &= cv2.resize(valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    edge_maps = []
    for image in (cad, photo):
        gray = cv2.cvtColor(cv2.resize(image, size), cv2.COLOR_BGR2GRAY)
        edge_maps.append(cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 90))
    expected = cv2.dilate(edge_maps[0], np.ones((15, 15), np.uint8))
    novel = ((edge_maps[1] > 0) & (expected == 0) & inside & (excluded == 0)).astype(np.uint8) * 255
    linked = cv2.morphologyEx(novel, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(linked)
    boxes = []
    # shortcut: compact novel edges are review candidates, not identified or confirmed extra parts.
    for index in range(1, count):
        x, y, width, height, area = map(int, stats[index])
        if area < 40 or min(width, height) < 8 or max(width, height) / min(width, height) > 4:
            continue
        if width * height > surface.size * 0.02:
            continue
        if clearance[y + height // 2, x + width // 2] < max(12, min(size) * 0.02):
            continue
        if np.count_nonzero(novel[components == index]) < 20:
            continue
        x0, y0 = max(0, round((x - 4) / scale)), max(0, round((y - 4) / scale))
        x1, y1 = (
            min(labels.shape[1], round((x + width + 4) / scale)),
            min(labels.shape[0], round((y + height + 4) / scale)),
        )
        boxes.append((x0, y0, x1 - x0, y1 - y0))
    return [
        UnmappedFeature(f"U{index}", box)
        for index, box in enumerate(sorted(boxes, key=lambda b: (b[1], b[0])), 1)
    ]
