from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.skipif(not Path("data/0000.json").is_file(), reason="Assignment images stay local")
def test_inspection_ui_shows_normal_and_missing_part_results():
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
