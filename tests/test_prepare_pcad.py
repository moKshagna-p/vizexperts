import json

import pytest

from vizexperts import prepare_pcad


def test_preparation_selects_inputs_and_renames_upstream_renders(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_pcad, "CORNERS", {0: []})
    photos, renders, cad = [tmp_path / name for name in ("photos", "renders", "cad")]
    for frame in (0, 6, 60, 66):
        sources = [photos / "train/good" / f"{number:03}.png" for number in (frame, frame + 1)]
        sources.append(renders / f"render_{frame}.png")
        sources.extend(
            photos / "test" / f"defect-{corner}" / f"{frame:03}.png"
            for corner in ("bottom-left", "bottom-right", "top-left", "top-right")
        )
        for source in sources:
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(source.name.encode())
    cad.mkdir()
    for name in (
        "body",
        "connector_bottom_left",
        "connector_bottom_right",
        "connector_top_left",
        "connector_top_right",
    ):
        (cad / f"2700642_{name}.stl").write_bytes(name.encode())
    (renders / "render_99.png").write_bytes(b"unselected")
    output = tmp_path / "prepared"

    manifest = prepare_pcad.prepare_inputs(photos, renders, cad, output)

    assert len(manifest["files"]) == 33
    assert (output / "renders/006.png").read_bytes() == b"render_6.png"
    assert (output / "test/defect-top-left/066.png").read_bytes() == b"066.png"
    assert (output / "cad/2700642_body.stl").read_bytes() == b"body"
    assert not (output / "renders/099.png").exists()
    assert not (output / "ground_truth").exists()
    assert json.loads((output / "manifest.json").read_text()) == manifest


def test_missing_sources_are_rejected_before_writing_outputs(tmp_path):
    destination = tmp_path / "prepared"
    with pytest.raises(FileNotFoundError, match="Required source file"):
        prepare_pcad.prepare_inputs(tmp_path, tmp_path, tmp_path, destination)
    assert not destination.exists()
