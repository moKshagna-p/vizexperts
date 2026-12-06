import cv2
import numpy as np
import pytest

from vizexperts.appearance import reference_colour_support
from vizexperts.inspection import classify_part


@pytest.fixture
def coloured_part():
    reference = np.full((160, 200, 3), 100, np.uint8)
    bbox = (50, 40, 80, 80)
    region = np.ones((80, 80), np.uint8)
    reference[40:120, 50:130] = (55, 150, 60)
    return reference, region, bbox


def test_textured_background_does_not_replace_expected_coloured_part(coloured_part):
    reference, region, bbox = coloured_part
    query = reference.copy()
    texture = np.random.default_rng(831).integers(40, 210, (80, 80), dtype=np.uint8)
    query[40:120, 50:130] = texture[:, :, None]
    assert reference_colour_support(reference, query, region, bbox) == 0
    assert classify_part(reference, query, region, bbox)[0] == "missing"


def test_expected_colour_survives_darkening_and_shape_rotation(coloured_part):
    reference, region, bbox = coloured_part
    query = (reference.astype(np.float32) * 0.35).astype(np.uint8)
    cv2.line(query, (60, 50), (120, 110), (70, 70, 70), 4)
    assert classify_part(reference, query, region, bbox)[0] == "present"


def test_grey_and_inconsistent_reference_colours_do_not_activate_colour_check(coloured_part):
    reference, region, bbox = coloured_part
    grey = cv2.cvtColor(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert reference_colour_support(grey, grey, region, bbox) is None
    reference[40:80, 50:130] = (150, 60, 55)
    assert reference_colour_support(reference, reference, region, bbox) is None


def test_hue_wraparound_and_partial_colour_require_correct_decisions(coloured_part):
    reference, region, bbox = coloured_part
    hsv = np.full((160, 200, 3), (179, 180, 150), dtype=np.uint8)
    reference = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    hsv[:, :, 0] = 1
    query = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert reference_colour_support(reference, query, region, bbox) == 1
    query[40:120, 50:90] = 100
    assert classify_part(reference, query, region, bbox)[0] == "missing"


def test_bimodal_hues_without_pixels_near_the_mean_are_uninformative(coloured_part):
    _, region, bbox = coloured_part
    hsv = np.full((160, 200, 3), (70, 180, 150), dtype=np.uint8)
    hsv[:, 90:, 0] = 96
    reference = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert reference_colour_support(reference, reference, region, bbox) is None


def test_cad_material_mismatch_disables_reflected_colour_evidence(coloured_part):
    reference, region, bbox = coloured_part
    cad = np.full_like(reference, 100)
    query = reference.copy()
    query[40:120, 50:130] = 100
    assert reference_colour_support(reference, query, region, bbox, cad) is None
    assert reference_colour_support(reference, query, region, bbox, reference) == 0


def test_remaining_boundary_cannot_hide_lost_reference_surface_detail():
    reference = np.full((200, 200, 3), 80, np.uint8)
    region = np.ones((80, 80), np.uint8)
    bbox = (60, 60, 80, 80)
    reference[60:140, 60:140] = 170
    for y in range(65, 135, 10):
        for x in range(65, 135, 10):
            cv2.circle(reference, (x, y), 2, (90, 90, 90), -1)
    query = reference.copy()
    query[63:137, 63:137] = 110

    assert classify_part(reference, reference, region, bbox)[0] == "present"
    assert classify_part(reference, query, region, bbox)[0] == "uncertain"
