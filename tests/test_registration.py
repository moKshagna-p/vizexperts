import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vizexperts.benchmark import PROFILES, perturb
from vizexperts.inspection import inspect, read_image
from vizexperts.registration import estimate_transform, normalize_lighting
from vizexperts.report import COLORS, annotated


@pytest.fixture
def textured_assembly(tmp_path):
    rng = np.random.default_rng(713)
    labels = np.zeros((600, 800), np.uint8)
    labels[60:540, 80:720] = 1
    polygon = np.array([[350, 250], [400, 220], [450, 250], [450, 310], [400, 340], [350, 310]])
    cv2.fillPoly(labels, [polygon], 2)
    image = np.full((600, 800, 3), 30, np.uint8)
    texture = cv2.GaussianBlur(rng.integers(65, 155, (600, 800), dtype=np.uint8), (5, 5), 0)
    image[labels == 1] = texture[labels == 1, None]
    for point in rng.integers([110, 90], [690, 510], size=(100, 2)):
        if labels[point[1], point[0]] == 1:
            cv2.circle(image, tuple(point), 3, (145, 145, 145), -1)
    image[labels == 2] = 220
    cv2.line(image, (370, 270), (425, 300), (150, 150, 150), 5)
    mask = np.zeros_like(image)
    mask[:, :, 2] = labels
    for name, pixels in [("FG_00.png", image), ("BG_00.png", image), ("Mask_00_00.bmp", mask)]:
        assert cv2.imwrite(str(tmp_path / name), pixels)
    (tmp_path / "0000.json").write_text(
        json.dumps(
            {
                "Mask_00_00.bmp": [
                    {"Name": "Casing", "StencilValue": 1},
                    {"Name": "Bolt", "StencilValue": 2},
                ]
            }
        )
    )
    return tmp_path, image, labels


def test_perspective_registration_recovers_known_geometry_under_darkening(textured_assembly):
    _, image, labels = textured_assembly
    corners = np.float32([[0, 0], [799, 0], [799, 599], [0, 599]])
    truth = cv2.getPerspectiveTransform(
        corners, np.float32([[35, 25], [760, 5], [790, 555], [15, 590]])
    )
    query = cv2.warpPerspective(image, truth, (800, 600))
    query = (query.astype(np.float32) * 0.45).astype(np.uint8)
    transform, inliers = estimate_transform(image, query, labels)
    assert transform is not None and inliers >= 8
    errors = np.linalg.norm(
        cv2.perspectiveTransform(corners[None], transform)
        - cv2.perspectiveTransform(corners[None], truth),
        axis=-1,
    )
    assert errors.max() < 2


def test_registration_rejects_unrelated_content(textured_assembly):
    _, image, labels = textured_assembly
    transform, _ = estimate_transform(image, np.full_like(image, 90), labels)
    assert transform is None


def test_brightened_same_pose_retains_identity_geometry(textured_assembly):
    _, reference, labels = textured_assembly
    query = np.clip(reference.astype(np.float32) * 1.7, 0, 255).astype(np.uint8)
    transform, _ = estimate_transform(reference, query, labels)
    assert transform is not None
    points = np.float32([[[100, 100], [700, 500], [400, 300]]])
    assert np.linalg.norm(cv2.perspectiveTransform(points, transform) - points, axis=-1).max() < 1


def test_tiny_upload_has_an_actionable_validation_error(tmp_path):
    path = tmp_path / "tiny.png"
    assert cv2.imwrite(str(path), np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(ValueError, match="at least 32"):
        read_image(path)


def test_normalization_restores_casing_without_reconstructing_a_missing_bolt(textured_assembly):
    _, reference, labels = textured_assembly
    query = reference.copy()
    query[labels == 2] = 110
    query = (query.astype(np.float32) * 0.45).astype(np.uint8)
    corrected = normalize_lighting(reference, query, labels, np.ones(labels.shape, bool))
    interior = cv2.erode((labels == 2).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    assert corrected[interior].std() < 2
    assert 95 < corrected[interior].mean() < 120


def test_resized_rotated_missing_part_photo_is_inspected_in_reference_coordinates(
    textured_assembly,
):
    directory, reference, labels = textured_assembly
    query = reference.copy()
    query[labels == 2] = 110
    transform = cv2.getRotationMatrix2D((400, 300), 11, 0.85)
    query = cv2.warpAffine(query, transform, (800, 600))
    query = cv2.resize(query, (1000, 750))
    query_path = directory / "new-camera.png"
    assert cv2.imwrite(str(query_path), query)
    result = inspect(directory, query_path)
    assert result.cad_to_image is not None
    assert [part.status for part in result.parts] == ["present", "missing"]


@pytest.mark.parametrize("level", [0, 255])
def test_lost_exposure_is_reviewed_instead_of_counted_as_missing(textured_assembly, level):
    directory, reference, _ = textured_assembly
    path = directory / "blackout.png"
    assert cv2.imwrite(str(path), np.full_like(reference, level))
    result = inspect(directory, path)
    assert all(part.status == "uncertain" for part in result.parts)
    assert result.cad_to_image is None


def test_cropped_part_is_not_counted_as_missing(textured_assembly):
    directory, reference, _ = textured_assembly
    path = directory / "cropped.png"
    assert cv2.imwrite(str(path), reference[:, :420])
    result = inspect(directory, path)
    assert result.parts[1].status == "uncertain"


def test_overlay_projects_the_detected_part_into_query_coordinates(textured_assembly):
    directory, image, labels = textured_assembly
    result = inspect(directory, directory / "BG_00.png")
    transform = [[1, 0, 50], [0, 1, 20], [0, 0, 1]]
    overlay = np.array(annotated(image, labels, [result.parts[1]], transform))
    assert tuple(overlay[270, 400]) == COLORS["present"]
    assert tuple(overlay[250, 350]) != COLORS["present"]


def test_stress_profiles_preserve_foreground_visibility(textured_assembly):
    _, image, labels = textured_assembly
    x, y, width, height = cv2.boundingRect((labels > 0).astype(np.uint8))
    corners = np.float32(
        [[x, y], [x + width - 1, y], [x + width - 1, y + height - 1], [x, y + height - 1]]
    )
    for profile in PROFILES:
        altered, transform = perturb(image, labels, profile)
        projected = cv2.perspectiveTransform(corners[None], transform)[0]
        assert altered.dtype == np.uint8 and altered.shape == image.shape
        assert np.all(projected >= 0)
        assert np.all(projected[:, 0] < image.shape[1])
        assert np.all(projected[:, 1] < image.shape[0])
        if profile == "original":
            assert np.array_equal(altered, image)


DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "0000.json").is_file(), reason="Assignment images stay local")
@pytest.mark.parametrize("profile", ["rotate_12", "perspective"])
def test_resampling_preserves_erased_bolt_detection(tmp_path, profile):
    from vizexperts.inspection import read_image, read_labels

    image, _ = perturb(
        read_image(DATA / "BG_00_TestImage3.png"), read_labels(DATA / "Mask_00_00.bmp"), profile
    )
    query = tmp_path / "query.png"
    assert cv2.imwrite(str(query), image)
    result = inspect(DATA, query)
    assert {part.stencil for part in result.parts if part.status == "missing"} == {25}


@pytest.mark.skipif(not (DATA / "0000.json").is_file(), reason="Assignment images stay local")
def test_gamma_does_not_turn_an_erased_bolt_into_a_present_part(tmp_path):
    from vizexperts.inspection import read_labels

    image, _ = perturb(
        read_image(DATA / "BG_00_TestImage3.png"), read_labels(DATA / "Mask_00_00.bmp"), "gamma"
    )
    path = tmp_path / "gamma.png"
    assert cv2.imwrite(str(path), image)
    result = inspect(DATA, path)
    assert result.cad_to_image is not None
    assert next(part for part in result.parts if part.stencil == 25).status in {
        "missing",
        "uncertain",
    }


def test_four_file_feature_registration_uses_cad_and_retains_a_missing_part(textured_assembly):
    directory, image, labels = textured_assembly
    (directory / "BG_00.png").unlink()
    image[labels == 2] = 110
    transform = cv2.getRotationMatrix2D((400, 300), 11, 0.85)
    query = cv2.warpAffine(image, transform, (800, 600))
    query = cv2.resize(query, (1000, 750))
    query_path = directory / "part_Real.png"
    assert cv2.imwrite(str(query_path), query)
    result = inspect(directory, query_path)
    assert result.cad_to_image is not None
    assert result.registration_method == "CAD-to-photo SIFT homography"
    assert [p.status for p in result.parts] == ["present", "missing"]


@pytest.mark.parametrize("shape", [(32, 40000), (40000, 32)])
def test_local_image_loader_rejects_extreme_sides(tmp_path, shape):
    image = np.full((*shape, 3), 100, np.uint8)
    path = tmp_path / "wide.png"
    assert cv2.imwrite(str(path), image)
    with pytest.raises(ValueError, match="32766"):
        read_image(path)
