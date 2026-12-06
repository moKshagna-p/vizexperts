import json
import subprocess
import sys


def test_cli_exports_an_inspection_without_private_data(assembly):
    directory, _, _ = assembly
    destination = directory / "output"
    result = subprocess.run(
        [sys.executable, "-m", "vizexperts.cli", str(directory), "--output", str(destination)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Saved 1 inspections" in result.stdout
    assert (destination / "submission.pdf").read_bytes().startswith(b"%PDF")
    summary = json.loads((destination / "summary.json").read_text())
    assert summary[0]["counts"] == {"present": 2, "not_observable": 1}
    parts = json.loads((destination / "01-BG_00" / "results.json").read_text())["parts"]
    assert [part["status"] for part in parts] == ["present", "present", "not_observable"]


def test_cli_discovers_the_four_assignment_suffix_files(assembly):
    directory, image, labels = assembly
    (directory / "BG_00.png").unlink()
    (directory / "FG_00.png").rename(directory / "part_CAD.png")
    (directory / "0000.json").rename(directory / "part_PartNamesToPixelMap.json")
    (directory / "Mask_00_00.bmp").rename(directory / "part_Mask.png")
    import cv2

    image[labels == 2] = 100
    assert cv2.imwrite(str(directory / "part_Real.jpeg"), image)
    destination = directory / "output"
    result = subprocess.run(
        [sys.executable, "-m", "vizexperts.cli", str(directory), "--output", str(destination)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Saved 1 inspections" in result.stdout
    parts = json.loads((destination / "01-part_Real/results.json").read_text())["parts"]
    assert [part["status"] for part in parts] == ["present", "missing", "not_observable"]
