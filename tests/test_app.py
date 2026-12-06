from pathlib import Path

import cv2
import pytest
from streamlit.testing.v1 import AppTest


def test_ui_inspects_generated_present_and_missing_parts(assembly, monkeypatch):
    monkeypatch.setenv("VIZEXPERTS_DEMO_MODE", "false")
    directory, image, labels = assembly
    for y in (100, 320):
        cv2.putText(image, "REFERENCE", (70, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
    assert cv2.imwrite(str(directory / "BG_00.png"), image)
    query = directory / "BG_missing.png"
    image[labels == 2] = (100, 100, 100)
    assert cv2.imwrite(str(query), image)
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=45
    ).run()
    app.text_input[0].set_value(str(directory)).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["2", "0", "0", "1"]
    app.selectbox[1].select(query).run()
    app.button[0].click().run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["1", "1", "0", "1"]


@pytest.mark.skipif(not Path("data/0000.json").is_file(), reason="Assignment images stay local")
def test_inspection_ui_shows_normal_and_missing_part_results(monkeypatch):
    monkeypatch.setenv("VIZEXPERTS_DEMO_MODE", "false")
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=45
    ).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["14", "0", "0", "18"]
    assert any("U markers" in warning.value for warning in app.warning)
    app.selectbox[1].select(Path("data/BG_00_TestImage.png")).run()
    app.button[0].click().run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["12", "2", "0", "18"]


@pytest.mark.parametrize("mode", [None, "true", "invalid"])
def test_hosted_demo_defaults_to_bundled_samples_and_disables_uploads(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv("VIZEXPERTS_DEMO_MODE", raising=False)
    else:
        monkeypatch.setenv("VIZEXPERTS_DEMO_MODE", mode)
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=45
    ).run()
    assert not app.exception
    assert not app.text_input
    assert not app.get("file_uploader")
    assert "Generated sample images" in app.info[0].value
    app.selectbox[1].select(
        Path(__file__).resolve().parents[1] / "demo/assembly/BG_01_Missing_two_nuts.png"
    ).run()
    app.button[0].click().run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["3", "2", "0", "1"]
