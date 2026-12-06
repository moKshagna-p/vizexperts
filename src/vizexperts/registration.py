"""Register a query to a real photo whose CAD alignment has been verified."""

import cv2
import numpy as np


def feature_image(image):
    scale = min(1.0, 1400 / max(image.shape[:2]))
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    gray = cv2.cvtColor(cv2.resize(image, size), cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(gray), scale


def estimate_transform(reference, query, labels):
    source, source_scale = feature_image(reference)
    target, target_scale = feature_image(query)
    foreground = cv2.resize(
        (labels > 0).astype(np.uint8) * 255, source.shape[::-1], interpolation=cv2.INTER_NEAREST
    )
    if reference.shape == query.shape:
        signatures = []
        for gray in (source, target):
            gradient = cv2.magnitude(
                cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
            )
            values = cv2.GaussianBlur(gradient, (5, 5), 0)[foreground > 0]
            signatures.append(values - values.mean())
        first_signature, second_signature = signatures
        denominator = np.linalg.norm(first_signature) * np.linalg.norm(second_signature)
        # Strong foreground edge agreement verifies an unchanged pose despite clipped feature descriptors.
        if denominator > 0 and float(first_signature @ second_signature / denominator) >= 0.92:
            return np.eye(3), 0
    detector = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.02)
    keypoints1, descriptors1 = detector.detectAndCompute(source, foreground)
    keypoints2, descriptors2 = detector.detectAndCompute(target, None)
    if descriptors1 is None or descriptors2 is None or len(descriptors2) < 2:
        return None, 0
    pairs = cv2.BFMatcher().knnMatch(descriptors1, descriptors2, k=2)
    matches = [
        pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
    ]
    if len(matches) < 8:
        return None, 0
    first = np.float32([keypoints1[m.queryIdx].pt for m in matches])
    second = np.float32([keypoints2[m.trainIdx].pt for m in matches])
    transform, mask = cv2.findHomography(first, second, cv2.USAC_MAGSAC, 3)
    if transform is None or mask is None or not np.all(np.isfinite(transform)):
        return None, 0
    inliers = mask.ravel().astype(bool)
    count = int(inliers.sum())
    if count < 8 or count / len(matches) < 0.5:
        return None, count
    coverage = cv2.contourArea(cv2.convexHull(first[inliers])) / max(
        1, np.count_nonzero(foreground)
    )
    if coverage < 0.10:
        return None, count
    transform = (
        np.diag([1 / target_scale, 1 / target_scale, 1])
        @ transform
        @ np.diag([source_scale, source_scale, 1])
    )
    height, width = labels.shape
    corners = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    projected = cv2.perspectiveTransform(corners[None], transform)[0]
    area = cv2.contourArea(projected, oriented=True)
    if (
        not cv2.isContourConvex(projected)
        or not 0.08 < area / (query.shape[0] * query.shape[1]) < 8
    ):
        return None, count
    if np.linalg.cond(transform) > 1e8:
        return None, count
    return transform, count


def normalize_lighting(reference, aligned, labels, valid):
    # shortcut: the largest region is the casing datum; other layouts need explicit calibration regions.
    stable = np.zeros(labels.shape, np.uint8)
    values, counts = np.unique(labels, return_counts=True)
    counts[values == 0] = 0
    if counts.max() > labels.size * 0.02:
        stable[labels == values[np.argmax(counts)]] = 1
    stable = cv2.erode(stable, np.ones((15, 15), np.uint8))
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    stable &= valid.astype(np.uint8)
    stable[(gray < 5) | (gray > 250)] = 0
    if np.count_nonzero(stable) < 100:
        return aligned
    size = (700, max(1, round(gray.shape[0] * 700 / gray.shape[1])))
    weights = cv2.resize(stable.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    ratios = (reference_gray.astype(np.float32) + 8) / (gray.astype(np.float32) + 8)
    weighted = cv2.resize(ratios * stable, size, interpolation=cv2.INTER_AREA)
    weights = cv2.GaussianBlur(weights, (0, 0), 12)
    weighted = cv2.GaussianBlur(weighted, (0, 0), 12)
    global_gain = float(np.median(ratios[stable > 0]))
    gain = np.divide(
        weighted, weights, out=np.full_like(weights, global_gain), where=weights > 0.01
    )
    gain = cv2.resize(np.clip(gain, 0.25, 4), gray.shape[::-1])
    corrected = np.empty_like(aligned)
    for channel in range(3):
        values = aligned[:, :, channel].astype(np.float32)
        values *= gain
        np.clip(values, 0, 255, out=values)
        corrected[:, :, channel] = values.astype(np.uint8)
    return corrected
