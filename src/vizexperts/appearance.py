"""Reference-colour evidence for consistently coloured assembly components."""

import cv2
import numpy as np


def reference_colour_support(reference, query, region, bbox, cad=None):
    """Return localized expected-colour support, or None for uninformative references."""
    x, y, width, height = bbox
    distance = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    interior = distance > max(1, 0.15 * distance.max())
    if np.count_nonzero(interior) < 30:
        return None
    ref = cv2.cvtColor(reference[y : y + height, x : x + width], cv2.COLOR_BGR2HSV)[interior]
    chromatic = (ref[:, 1] >= 50) & (ref[:, 2] >= 30)
    if chromatic.mean() < 0.60:
        return None
    angles = ref[chromatic, 0].astype(np.float32) * (2 * np.pi / 180)
    mean = np.mean(np.exp(1j * angles))
    if abs(mean) < 0.90:
        return None
    hue = (np.angle(mean) * 180 / (2 * np.pi)) % 180

    def expected_colour(pixels):
        difference = np.abs(pixels[:, 0].astype(np.float32) - hue)
        difference = np.minimum(difference, 180 - difference)
        return (difference <= 12) & (pixels[:, 1] >= 40) & (pixels[:, 2] >= 20)

    if cad is not None:
        model = cv2.cvtColor(cad[y : y + height, x : x + width], cv2.COLOR_BGR2HSV)[interior]
        # Reflections on metal are not reliable intrinsic colour evidence.
        chromatic_model = (model[:, 1] >= 40) & (model[:, 2] >= 20)
        if chromatic_model.mean() < 0.20 or expected_colour(model[chromatic_model]).mean() < 0.60:
            return None
    observed = cv2.cvtColor(query[y : y + height, x : x + width], cv2.COLOR_BGR2HSV)[interior]
    expected = np.zeros(region.shape, bool)
    matched = np.zeros(region.shape, bool)
    expected[interior] = expected_colour(ref)
    matched[interior] = expected_colour(observed)
    if np.count_nonzero(expected) < 30:
        return None
    cells = []
    for ys in np.array_split(np.arange(height), 4):
        for xs in np.array_split(np.arange(width), 4):
            selection = np.ix_(ys, xs)
            valid = expected[selection]
            if valid.sum() >= 10 and valid.mean() >= 0.60:
                cells.append(float(matched[selection][valid].mean()))
    if len(cells) < 4:
        return float(matched[expected].mean())
    # A removable subcomponent may occupy only part of a larger CAD component.
    # shortcut: colour loss can also mean occlusion or a wrong-colour part; review missing candidates.
    return float(np.quantile(cells, 0.25))
