from pathlib import Path

import cv2
import numpy as np
import pytest

from vizexperts.benchmark import perturb
from vizexperts.features import UnmappedFeature
from vizexperts.inspection import inspect, read_image, read_labels
from vizexperts.report import COLORS, annotated


def test_unmapped_overlay_uses_query_coordinates():
    image = np.zeros((400, 400, 3), np.uint8)
    labels = np.zeros((400, 400), np.uint8)
    feature = UnmappedFeature("U1", (80, 80, 40, 40))
    transform = [[1, 0, 30], [0, 1, 20], [0, 0, 1]]
    overlay = np.array(annotated(image, labels, [], transform, features=[feature]))
    assert tuple(overlay[100, 110]) == COLORS["uncertain"]
    assert tuple(overlay[80, 80]) != COLORS["uncertain"]


DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "0000.json").is_file(), reason="Assignment images stay local")
def test_casing_boundaries_in_second_view_are_not_reported_as_unmapped_features():
    case = DATA / "TestCase2"
    result = inspect(case, case / "BG_00.png")
    assert result.unmapped_features == []


@pytest.mark.skipif(not (DATA / "0000.json").is_file(), reason="Assignment images stay local")
def test_reported_fastener_is_flagged_after_rotation_and_lighting_change(tmp_path):
    query, _ = perturb(
        read_image(DATA / "BG_00_TestImage3.png"),
        read_labels(DATA / "Mask_00_00.bmp"),
        "rotate_7_dim",
    )
    path = tmp_path / "query.png"
    assert cv2.imwrite(str(path), query)
    result = inspect(DATA, path)
    assert any(
        x <= 1490 < x + width and y <= 560 < y + height
        for x, y, width, height in (f.bbox for f in result.unmapped_features)
    )
