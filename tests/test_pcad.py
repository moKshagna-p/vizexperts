import json
import struct

import cv2
import numpy as np
import pytest

from vizexperts import pcad
from vizexperts.pcad import CORNERS, XYZ, camera, rasterize, read_stl, summary


def test_binary_stl_preserves_component_geometry_and_rejects_corruption(tmp_path):
    path = tmp_path / "component.stl"
    triangle = [0, 0, 1, 0, 0, 100, 100, 0, 100, 0, 100, 100]
    path.write_bytes(bytes(80) + struct.pack("<I12fH", 1, *triangle, 0))
    assert read_stl(path).shape == (1, 3, 3)
    np.testing.assert_allclose(read_stl(path)[0, 1], [1, 0, 1])
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="triangle count"):
        read_stl(path)
    triangle[3] = float("nan")
    path.write_bytes(bytes(80) + struct.pack("<I12fH", 1, *triangle, 0))
    with pytest.raises(ValueError, match="Nonfinite"):
        read_stl(path)


def test_camera_projects_both_cad_faces_to_annotated_corners():
    matrix = camera(CORNERS[0], 0)
    projected = np.c_[XYZ, np.ones(6)] @ matrix.T
    projected = projected[:, :2] / projected[:, 2:]
    assert np.linalg.norm(projected - CORNERS[0], axis=1).max() < 2


def test_projection_keeps_near_component_visible_over_far_component():
    triangles = np.float64(
        [[[10, 10, 1], [40, 10, 1], [10, 40, 1]], [[20, 20, 2], [80, 20, 2], [20, 80, 2]]]
    )
    matrix = np.c_[np.eye(3), np.zeros(3)]
    labels = rasterize(triangles, [1, 2], matrix)
    assert labels[15, 15] == 1
    triangles[0, :, 2] = -1
    with pytest.raises(ValueError, match="in front"):
        rasterize(triangles, [1, 2], matrix)


def test_review_is_counted_as_unresolved_instead_of_correct():
    rows = [
        {
            "registered": True,
            "parts": [
                {"expected": "missing", "predicted": "uncertain"},
                {"expected": "present", "predicted": "missing"},
                {"expected": "missing", "predicted": "missing"},
            ],
        }
    ]
    result = summary(rows, "predicted")
    assert result["parts"] == 3 and result["correct"] == 1
    assert result["missing_total"] == 2 and result["missing_found"] == 1
    assert result["false_missing"] == result["review"] == 1


def test_full_pipeline_evaluation_keeps_the_apps_alignment_gate(assembly, monkeypatch):
    directory, image, labels = assembly
    monkeypatch.setattr(pcad, "CORNERS", {0: []})
    monkeypatch.setattr(pcad, "PARTS", {2: "connector_bottom_right"})
    root = directory / "pcad"
    image = cv2.resize(image, (800, 800))
    labels = cv2.resize(labels, (800, 800), interpolation=cv2.INTER_NEAREST)
    shifted = cv2.warpAffine(image, np.float32([[1, 0, 140], [0, 1, 130]]), (800, 800))
    entries = next(iter(json.loads((directory / "0000.json").read_text()).values()))
    calibration = []
    for frame in (6, 66):
        case = root / "projected" / f"{frame:03}"
        images = {
            case / "labels.png": labels,
            case / "FG_00.png": image,
            case / "BG_00.png": shifted,
            root / "renders" / f"{frame:03}.png": image,
            root / "train/good" / f"{frame:03}.png": shifted,
            root / "train/good" / f"{frame + 1:03}.png": shifted,
            root / "test/defect-bottom-right" / f"{frame:03}.png": shifted,
        }
        for path, pixels in images.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(path), pixels)
        (case / "0000.json").write_text(json.dumps({"labels.png": entries}))
        calibration.append({"frame": frame, "affine": [[1, 0, 0], [0, 1, 0]]})
    (root / "projection-calibration.json").write_text(json.dumps(calibration))

    rows = pcad.evaluate(root, "heldout")

    assert len(rows) == 4
    assert any(row["registered"] for row in rows)
    assert not any(row["full_pipeline_registered"] for row in rows)
    assert all(part["full_pipeline"] == "uncertain" for row in rows for part in row["parts"])
    result = summary(rows, "full_pipeline", "full_pipeline_registered")
    assert result["registered_images"] == 0
    assert result["review"] == 4 and result["correct"] == 0
