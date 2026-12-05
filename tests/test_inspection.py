import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vizexperts.inspection import inspect, load_case, read_labels
from vizexperts.report import architecture_image, export, inventory_image


@pytest.fixture
def assembly(tmp_path):
    labels = np.zeros((400, 400), np.uint8)
    labels[40:360, 40:360] = 1
    polygon = np.array([[175, 155], [225, 155], [250, 200], [225, 245], [175, 245], [150, 200]])
    cv2.fillPoly(labels, [polygon], 2)
    cad = np.zeros((400, 400, 3), np.uint8)
    cad[labels == 1] = (100, 100, 100)
    cad[labels == 2] = (210, 210, 210)
    rgb_mask = np.zeros_like(cad)
    rgb_mask[:, :, 2] = labels
    cv2.imwrite(str(tmp_path / "Mask_00_00.bmp"), rgb_mask)
    cv2.imwrite(str(tmp_path / "FG_00.png"), cad)
    cv2.imwrite(str(tmp_path / "BG_00.png"), cad)
    mapping = {
        "Mask_00_00.bmp": [
            {"Name": "Casing", "StencilValue": 1},
            {"Name": "Front bolt", "StencilValue": 2},
            {"Name": "Hidden rear nut", "StencilValue": 3},
        ]
    }
    (tmp_path / "0000.json").write_text(json.dumps(mapping))
    return tmp_path, cad, labels


def test_red_channel_mask_preserves_ids(assembly):
    directory, _, labels = assembly
    assert np.array_equal(read_labels(directory / "Mask_00_00.bmp"), labels)


def test_present_part_and_hidden_part_are_distinguished(assembly):
    directory, _, _ = assembly
    result = inspect(directory, directory / "BG_00.png")
    assert [part.status for part in result.parts] == ["present", "present", "not_observable"]
    assert result.unmapped_features == []


def test_new_visible_shape_on_a_cad_surface_is_reviewed_without_an_invented_part_id(assembly):
    directory, image, _ = assembly
    cv2.circle(image, (95, 95), 18, (20, 20, 20), -1)
    assert cv2.imwrite(str(directory / "BG_00.png"), image)
    result = inspect(directory, directory / "BG_00.png")
    assert len(result.unmapped_features) == 1
    feature = result.unmapped_features[0]
    assert feature.tag == "U1" and feature.status == "review"
    x, y, width, height = feature.bbox
    assert x < 95 < x + width and y < 95 < y + height
    assert "stencil" not in result.to_dict()["unmapped_features"][0]


def test_removed_bolt_is_missing_without_marking_casing_missing(assembly):
    directory, image, labels = assembly
    image[labels == 2] = (100, 100, 100)
    cv2.imwrite(str(directory / "BG_00.png"), image)
    result = inspect(directory, directory / "BG_00.png")
    assert [part.status for part in result.parts] == ["present", "missing", "not_observable"]


def test_wrong_alignment_produces_review_instead_of_presence_decisions(assembly):
    directory, image, _ = assembly
    shifted = cv2.warpAffine(image, np.float32([[1, 0, 70], [0, 1, 65]]), (400, 400))
    cv2.imwrite(str(directory / "BG_00.png"), shifted)
    result = inspect(directory, directory / "BG_00.png")
    assert result.alignment_support < 0.70
    assert [part.status for part in result.parts[:2]] == ["uncertain", "uncertain"]


def test_mask_noise_does_not_turn_hidden_part_into_visible_part(assembly):
    directory, _, labels = assembly
    mask = np.zeros((*labels.shape, 3), np.uint8)
    mask[:, :, 2] = labels
    mask[10:12, 10:12, 2] = 3
    cv2.imwrite(str(directory / "Mask_00_00.bmp"), mask)
    result = inspect(directory, directory / "BG_00.png")
    assert result.parts[2].status == "not_observable"


def test_unverified_reference_canvas_does_not_produce_decisions(assembly):
    directory, image, _ = assembly
    cv2.imwrite(str(directory / "BG_00.png"), image[:200])
    result = inspect(directory, directory / "BG_00.png")
    assert result.cad_to_image is None
    assert all(part.status == "uncertain" for part in result.parts[:2])


@pytest.mark.parametrize("value", [0, 256, "2", True])
def test_invalid_mapping_ids_are_rejected(assembly, value):
    directory, _, _ = assembly
    path = directory / "0000.json"
    mapping = json.loads(path.read_text())
    mapping["Mask_00_00.bmp"][1]["StencilValue"] = value
    path.write_text(json.dumps(mapping))
    with pytest.raises(ValueError, match="IDs"):
        load_case(directory)


def test_reports_include_all_parts_and_images(assembly):
    directory, _, _ = assembly
    result = inspect(directory, directory / "BG_00.png")
    destination = directory / "output"
    page = export(directory, directory / "BG_00.png", result, destination)
    assert page.width > 0
    assert {p.name for p in destination.iterdir()} == {
        "report.png",
        "cad.png",
        "real.png",
        "results.json",
        "parts.csv",
    }
    assert len(json.loads((destination / "results.json").read_text())["parts"]) == 3
    assert "Hidden rear nut" in (destination / "parts.csv").read_text()
    inventory_image(result).save(destination / "inventory.png")
    architecture_image().save(destination / "architecture.png")


DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "0000.json").is_file(), reason="Assignment images stay local")
@pytest.mark.parametrize(
    "case,image,missing",
    [
        ("", "BG_00.png", set()),
        ("", "BG_00_TestImage.png", {10, 24}),
        ("", "BG_00_TestImage2.png", set()),
        ("", "BG_00_TestImage3.png", {25}),
        ("TestCase2", "BG_00.png", {30, 31}),
    ],
)
def test_supplied_examples_match_visually_reviewed_missing_parts(case, image, missing):
    directory = DATA / case
    result = inspect(directory, directory / image)
    assert len(result.parts) == 32
    assert {part.stencil for part in result.parts if part.status == "missing"} == missing
    assert not any(part.status == "uncertain" for part in result.parts)
    assert any(part.status == "not_observable" for part in result.parts)


@pytest.mark.skipif(not (DATA / "0000.json").is_file(), reason="Assignment images stay local")
def test_visible_rear_left_fastener_without_a_cad_region_is_flagged_for_review():
    result = inspect(DATA, DATA / "BG_00_TestImage3.png")
    candidates = getattr(result, "unmapped_features", [])
    assert any(
        feature.bbox[0] <= 1490 < feature.bbox[0] + feature.bbox[2]
        and feature.bbox[1] <= 560 < feature.bbox[1] + feature.bbox[3]
        for feature in candidates
    ), "The visible rear-left fastener must not disappear just because the CAD mask lacks it"
    assert all(feature.status == "review" for feature in candidates)
