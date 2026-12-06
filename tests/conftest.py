import json

import cv2
import numpy as np
import pytest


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
    for filename, image in {"Mask_00_00.bmp": rgb_mask, "FG_00.png": cad, "BG_00.png": cad}.items():
        assert cv2.imwrite(str(tmp_path / filename), image)
    mapping = {
        "Mask_00_00.bmp": [
            {"Name": "Casing", "StencilValue": 1},
            {"Name": "Front bolt", "StencilValue": 2},
            {"Name": "Hidden rear nut", "StencilValue": 3},
        ]
    }
    (tmp_path / "0000.json").write_text(json.dumps(mapping))
    return tmp_path, cad, labels


@pytest.fixture
def four_uploads(assembly):
    directory, image, labels = assembly
    image[labels == 2] = 100
    ok, encoded = cv2.imencode(".jpeg", image)
    assert ok
    return {
        "real": ("assembly_Real.jpeg", encoded.tobytes()),
        "cad": ("assembly_CAD.png", (directory / "FG_00.png").read_bytes()),
        "mask": ("assembly_Mask.png", (directory / "Mask_00_00.bmp").read_bytes()),
        "mapping": ("assembly_PartNamesToPixelMap.json", (directory / "0000.json").read_bytes()),
    }
