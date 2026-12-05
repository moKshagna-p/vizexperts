import csv
import json
import textwrap
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .inspection import Inspection, largest_region, load_case, read_image

COLORS = {
    "present": (24, 132, 109),
    "missing": (202, 45, 56),
    "uncertain": (174, 107, 13),
    "not_observable": (102, 116, 132),
}

ARCHITECTURE = [
    (
        "Capture and CAD inputs",
        "Use calibrated camera intrinsics, distortion correction, actual CAD geometry, part identifiers, and engineering tolerances. A CAD screenshot alone does not supply metric dimensions.",
    ),
    (
        "Establish the coordinate frame",
        "Match stable casing features using XFeat + LighterGlue or a dense matcher such as RoMa v2. Fit and verify geometry with robust estimation. Use a separate homography for each planar face, or solve camera pose from 2D-to-3D CAD correspondences for a 3D assembly.",
    ),
    (
        "Check visibility and identify parts",
        "Project each CAD part using the estimated camera pose and a depth/visibility test. Associate detected real parts with projected CAD instances. Keep hidden, occluded, and low-confidence cases separate from missing parts.",
    ),
    (
        "Measure placement",
        "Compare part centres and orientation in a common CAD coordinate frame. Verify position and rotation against specified tolerances. Keep global alignment fixed to casing datums so a misplaced part cannot be aligned away.",
    ),
    (
        "Measure dimensions",
        "For a planar surface, use a known physical scale and rectified geometry to convert pixels to millimetres. For depth, thickness, or nonplanar parts, use calibrated stereo, multiple views, or a depth sensor. Monocular learned depth is not a metrology reference.",
    ),
    (
        "Decide and validate",
        "Propagate calibration and detection uncertainty into measurements. Report measured deviation, tolerance, units, and pass/fail/review status. Validate repeatability and errors on labelled captures with known dimensions and intentional defects.",
    ),
]


def font(size):
    return (
        ImageFont.truetype("DejaVuSans.ttf", size)
        if _has_dejavu()
        else ImageFont.load_default(size=size)
    )


def _has_dejavu():
    try:
        ImageFont.truetype("DejaVuSans.ttf", 12)
        return True
    except OSError:
        return False


def annotated(image, labels, parts, transform=None, features=()):
    if transform is not None:
        labels = cv2.warpPerspective(
            labels,
            np.asarray(transform, dtype=np.float64),
            image.shape[1::-1],
            flags=cv2.INTER_NEAREST,
        )
    scale = min(1.0, 1100 / image.shape[1])
    output = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    output = Image.fromarray(output).resize(
        (round(image.shape[1] * scale), round(image.shape[0] * scale))
    )
    draw = ImageDraw.Draw(output)
    label_boxes = []
    for part in parts:
        if part.status == "not_observable" or part.bbox is None:
            continue
        region, bbox, _ = largest_region(labels, part.stencil)
        if bbox is None:
            continue
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        x, y, width, _height = bbox
        color = COLORS[part.status]
        for contour in contours:
            points = [
                (round((px + x) * scale), round((py + y) * scale)) for px, py in contour[:, 0]
            ]
            if len(points) >= 3:
                draw.line(points + [points[0]], fill=color, width=3)
        anchor = (
            (round(x * scale) + 10, round(y * scale) + 10)
            if part.pixels > labels.size * 0.02
            else (round((x + width) * scale) + 4, max(0, round(y * scale) - 10))
        )
        text = str(part.stencil)
        box = draw.textbbox(anchor, text, font=font(19))
        while any(
            box[0] < placed[2] + 6
            and box[2] > placed[0] - 6
            and box[1] < placed[3] + 6
            and box[3] > placed[1] - 6
            for placed in label_boxes
        ):
            anchor = (anchor[0], anchor[1] + 24)
            box = draw.textbbox(anchor, text, font=font(19))
        label_boxes.append(box)
        draw.rectangle((box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3), fill=color)
        draw.text(anchor, text, fill="white", font=font(19))
    matrix = np.eye(3) if transform is None else np.asarray(transform, dtype=np.float64)
    for feature in features:
        x, y, width, height = feature.bbox
        corners = np.float32([[[x, y], [x + width, y], [x + width, y + height], [x, y + height]]])
        projected = cv2.perspectiveTransform(corners, matrix)[0] * scale
        points = [tuple(map(round, point)) for point in projected]
        color = COLORS["uncertain"]
        draw.line(points + [points[0]], fill=color, width=3)
        anchor = (
            min(output.width - 45, max(p[0] for p in points) + 4),
            max(0, min(p[1] for p in points) - 12),
        )
        box = draw.textbbox(anchor, feature.tag, font=font(19))
        draw.rectangle((box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3), fill=color)
        draw.text(anchor, feature.tag, fill="white", font=font(19))
    return output


def report_image(cad, real, labels, inspection):
    left = annotated(cad, labels, inspection.parts)
    right = annotated(
        real,
        labels,
        inspection.parts if inspection.cad_to_image is not None else [],
        inspection.cad_to_image,
        features=inspection.unmapped_features,
    )
    width = left.width + right.width + 90
    panel_height = max(left.height, right.height)
    canvas = Image.new("RGB", (width, panel_height + 440), "#f5f8fc")
    draw = ImageDraw.Draw(canvas)
    draw.text((30, 24), "VizExperts | Assembly inspection", fill="#18354c", font=font(36))
    draw.text((30, 76), inspection.image, fill="#4e6274", font=font(23))
    draw.text((30, 125), "CAD expected regions", fill="#18354c", font=font(25))
    draw.text(
        (left.width + 60, 125),
        "Real image | evidence at expected locations",
        fill="#18354c",
        font=font(25),
    )
    canvas.paste(left, (30, 170))
    canvas.paste(right, (left.width + 60, 170))
    y = panel_height + 190
    for status, color in COLORS.items():
        count = sum(p.status == status for p in inspection.parts)
        draw.text(
            (30, y), f"{status.replace('_', ' ').capitalize()}: {count}", fill=color, font=font(21)
        )
        y += 33
    missing = [f"{p.stencil}: {p.name}" for p in inspection.parts if p.status == "missing"]
    text = "Missing candidates: " + ("; ".join(missing) or "None")
    draw.text(
        (650, panel_height + 190),
        "\n".join(textwrap.wrap(text, 92)),
        fill="#18354c",
        font=font(20),
        spacing=6,
    )
    draw.text(
        (650, panel_height + 295),
        "Heuristic prototype. Missing, displaced and occluded parts may look alike.\nHidden CAD parts are not classified as missing. Labels are JSON stencil IDs.",
        fill="#4e6274",
        font=font(19),
        spacing=6,
    )
    if inspection.unmapped_features:
        draw.text(
            (650, panel_height + 365),
            f"U markers: {len(inspection.unmapped_features)} visible feature(s) without CAD part IDs; review required.",
            fill=COLORS["uncertain"],
            font=font(19),
        )
    return canvas


def architecture_image():
    canvas = Image.new("RGB", (1600, 1800), "#f5f8fc")
    draw = ImageDraw.Draw(canvas)
    draw.text((70, 60), "Placement and dimensional inspection", fill="#18354c", font=font(44))
    draw.text(
        (70, 130),
        "Problem 2 | proposed architecture, not implemented measurement",
        fill="#4e6274",
        font=font(25),
    )
    y = 230
    for number, (title, body) in enumerate(ARCHITECTURE, 1):
        draw.text((70, y), f"{number}. {title}", fill="#187c7d", font=font(30))
        lines = textwrap.wrap(body, 102)
        draw.text((70, y + 50), "\n".join(lines), fill="#18354c", font=font(24), spacing=10)
        y += 80 + len(lines) * 34
    return canvas


def inventory_image(result):
    canvas = Image.new("RGB", (1800, 1800), "#f5f8fc")
    draw = ImageDraw.Draw(canvas)
    draw.text((60, 45), result.image + " | Part inventory", fill="#18354c", font=font(34))
    draw.text(
        (60, 105),
        "All JSON parts. Not observable includes hidden parts and insufficient mask fragments.",
        fill="#4e6274",
        font=font(22),
    )
    draw.text((60, 170), "ID", fill="#18354c", font=font(22))
    draw.text((130, 170), "Part name", fill="#18354c", font=font(22))
    draw.text((1050, 170), "Result", fill="#18354c", font=font(22))
    draw.text((1410, 170), "Boundary support", fill="#18354c", font=font(22))
    for index, part in enumerate(result.parts):
        y = 220 + index * 42
        if index % 2 == 0:
            draw.rectangle((45, y - 5, 1750, y + 34), fill="#e8eff6")
        draw.text((60, y), str(part.stencil), fill="#18354c", font=font(21))
        draw.text((130, y), part.name, fill="#18354c", font=font(21))
        draw.text((1050, y), part.status.replace("_", " "), fill=COLORS[part.status], font=font(21))
        score = "N/A" if part.boundary_support is None else f"{part.boundary_support:.2f}"
        draw.text((1410, y), score, fill="#18354c", font=font(21))
    draw.text(
        (60, 1630),
        "Evidence scores are not probabilities. Results require visual review.\nThis prototype assesses presence at the expected position in the supplied camera views.",
        fill="#4e6274",
        font=font(22),
        spacing=9,
    )
    if result.unmapped_features:
        draw.text(
            (60, 1740),
            f"Unmapped physical features: {', '.join(f.tag for f in result.unmapped_features)}. No CAD part identity assigned.",
            fill=COLORS["uncertain"],
            font=font(22),
        )
    return canvas


def export(directory: Path, real_path: Path, result: Inspection, destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    cad, labels, _, _ = load_case(directory)
    real = read_image(real_path)
    page = report_image(cad, real, labels, result)
    page.save(destination / "report.png")
    annotated(cad, labels, result.parts).save(destination / "cad.png")
    annotated(
        real,
        labels,
        result.parts if result.cad_to_image is not None else [],
        result.cad_to_image,
        features=result.unmapped_features,
    ).save(destination / "real.png")
    (destination / "results.json").write_text(json.dumps(result.to_dict(), indent=2) + "\n")
    with (destination / "parts.csv").open("w", newline="") as handle:
        fields = list(asdict(result.parts[0]))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(part) for part in result.parts)
    return page
