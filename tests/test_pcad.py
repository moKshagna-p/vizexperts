import struct

import numpy as np
import pytest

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
