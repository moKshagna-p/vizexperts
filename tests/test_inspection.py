import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vizexperts.inspection import inspect, load_case, read_labels
from vizexperts.registration import normalize_lighting
from vizexperts.report import architecture_image, export, inventory_image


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


def test_large_fastener_is_not_used_to_fit_lighting_correction(assembly):
    _, reference, labels = assembly
    query = reference.copy()
    query[labels == 2] = 100
    corrected = normalize_lighting(reference, query, labels, np.ones(labels.shape, bool))
    interior = cv2.erode((labels == 2).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    assert np.abs(corrected[interior].astype(float) - query[interior]).max() <= 1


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


def test_four_file_case_detects_a_missing_part_without_a_healthy_photo(assembly):
    directory, image, labels = assembly
    (directory / "BG_00.png").unlink()
    image[labels == 2] = 100
    query = directory / "assembly_Real.jpeg"
    assert cv2.imwrite(str(query), image)
    result = inspect(directory, query)
    assert result.cad_to_image is not None
    assert [part.status for part in result.parts] == ["present", "missing", "not_observable"]


def test_assignment_suffix_filenames_load_the_existing_mapping_schema(assembly):
    directory, cad, labels = assembly
    (directory / "0000.json").rename(directory / "assembly_PartNamesToPixelMap.json")
    (directory / "FG_00.png").rename(directory / "assembly_CAD.png")
    (directory / "Mask_00_00.bmp").rename(directory / "assembly_Mask.png")
    loaded_cad, loaded_labels, entries, warnings = load_case(directory)
    assert np.array_equal(loaded_cad, cad)
    assert np.array_equal(loaded_labels, labels)
    assert len(entries) == 3
    assert warnings


@pytest.mark.parametrize("kind", ["shifted", "black", "white", "noise"])
def test_four_file_registration_rejects_unverified_photos(assembly, kind):
    directory, image, _ = assembly
    (directory / "BG_00.png").unlink()
    if kind == "shifted":
        image = cv2.warpAffine(image, np.float32([[1, 0, 70], [0, 1, 65]]), (400, 400))
    elif kind == "noise":
        image = np.random.default_rng(751).integers(0, 256, image.shape, dtype=np.uint8)
    else:
        image[:] = 0 if kind == "black" else 255
    query = directory / "assembly_Real.png"
    assert cv2.imwrite(str(query), image)
    result = inspect(directory, query)
    assert result.cad_to_image is None
    assert all(p.status == "uncertain" for p in result.parts[:2])


def test_cad_colour_is_not_used_as_a_healthy_physical_colour_reference(assembly):
    directory, image, labels = assembly
    cad = image.copy()
    cad[labels == 1] = (150, 75, 20)
    assert cv2.imwrite(str(directory / "FG_00.png"), cad)
    (directory / "BG_00.png").unlink()
    query = directory / "assembly_Real.png"
    assert cv2.imwrite(str(query), image)
    result = inspect(directory, query)
    assert [p.status for p in result.parts] == ["present", "present", "not_observable"]


def test_a_legacy_named_query_is_not_its_own_healthy_reference(assembly):
    directory, image, labels = assembly
    image[labels == 2] = 100
    photo = directory / "BG_00.png"
    assert cv2.imwrite(str(photo), image)
    result = inspect(directory, photo)
    assert result.registration_method == "CAD outline agreement"
    assert any("Four-file inspection" in warning for warning in result.warnings)
    assert [p.status for p in result.parts] == ["present", "missing", "not_observable"]


def test_foreground_lost_during_silhouette_downsampling_requires_review():
    from vizexperts.inspection import silhouette_support

    labels = np.zeros((32, 32766), np.uint8)
    labels[10:22, 100:32000] = 1
    image = np.repeat((labels * 100)[:, :, None], 3, axis=2)
    assert silhouette_support(labels, image) == 0
