import base64
import io
import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def button(app, label):
    return next(control for control in app.button if control.label == label)


def fake_uploads(monkeypatch, files):
    roles = {
        "Real photograph": "real",
        "CAD render": "cad",
        "Part mask": "mask",
        "Part names to pixel map": "mapping",
    }

    def uploader(label, **kwargs):
        if not kwargs["key"].endswith("-0"):
            return None
        name, content = files[roles[label]]
        upload = io.BytesIO(content)
        upload.name = name
        return upload

    monkeypatch.setattr(st, "file_uploader", uploader)


def test_ui_inspects_four_files_and_clears_inputs_and_results(four_uploads, monkeypatch):
    monkeypatch.delenv("VIZEXPERTS_DEMO_MODE", raising=False)
    fake_uploads(monkeypatch, four_uploads)
    app = AppTest.from_file(APP, default_timeout=45).run()
    app.radio[0].set_value("Upload four files").run()
    button(app, "Inspect assembly").click().run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["1", "1", "0", "1"]
    assert len(app.get("iframe")) == 2
    bundle = app.session_state["inspection"][1]
    for overlay in bundle[1:3]:
        assert overlay.startswith("data:image/png;base64,")
        assert base64.b64decode(overlay.split(",", 1)[1]).startswith(b"\x89PNG")
    for frame, mime, signature in zip(
        app.get("iframe"), ["application/pdf", "application/json"], [b"%PDF", b"{"]
    ):
        document = frame.proto.srcdoc
        assert "download=" in document and "/media/" not in document
        data = re.search(f'href="data:{mime};base64,([^"]+)"', document).group(1)
        assert base64.b64decode(data).startswith(signature)
    result = app.session_state["inspection"][1][0]
    assert result.image == "assembly_Real.jpeg"
    assert any("Four-file inspection" in warning for warning in result.warnings)
    button(app, "Clear uploaded files and results").click().run()
    assert not app.exception
    assert not app.metric
    assert not app.get("iframe")
    assert button(app, "Inspect assembly").disabled
    assert "inspection" not in app.session_state


def test_second_app_session_does_not_receive_the_first_sessions_results(four_uploads, monkeypatch):
    fake_uploads(monkeypatch, four_uploads)
    first = AppTest.from_file(APP, default_timeout=45).run()
    first.radio[0].set_value("Upload four files").run()
    button(first, "Inspect assembly").click().run()
    assert first.metric
    second = AppTest.from_file(APP, default_timeout=45).run()
    second.radio[0].set_value("Upload four files").run()
    assert not second.exception
    assert not second.metric
    assert not second.get("iframe")
    assert "inspection" not in second.session_state


def test_changed_upload_cannot_display_a_stale_result(four_uploads, monkeypatch):
    fake_uploads(monkeypatch, four_uploads)
    app = AppTest.from_file(APP, default_timeout=45).run()
    app.radio[0].set_value("Upload four files").run()
    button(app, "Inspect assembly").click().run()
    assert app.metric
    four_uploads["real"] = "other.png", four_uploads["cad"][1]
    app.run()
    assert not app.exception
    assert not app.metric
    assert "inspection" not in app.session_state


def test_invalid_upload_shows_an_actionable_error(four_uploads, monkeypatch):
    four_uploads["mapping"] = "invalid.json", b"{invalid"
    fake_uploads(monkeypatch, four_uploads)
    app = AppTest.from_file(APP, default_timeout=45).run()
    app.radio[0].set_value("Upload four files").run()
    button(app, "Inspect assembly").click().run()
    assert not app.exception
    assert any("Inspection could not run" in error.value for error in app.error)
    assert not app.metric


@pytest.mark.skipif(not Path("data/0000.json").is_file(), reason="Assignment images stay local")
def test_local_assignment_ui_shows_normal_and_missing_part_results(monkeypatch):
    monkeypatch.setenv("VIZEXPERTS_DEMO_MODE", "false")
    app = AppTest.from_file(APP, default_timeout=45).run()
    assert not app.exception
    assert not app.text_input
    button(app, "Inspect assembly").click().run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["14", "0", "0", "18"]
    assert any("U markers" in warning.value for warning in app.warning)
    app.selectbox[1].select(APP.parent / "data/BG_00_TestImage.png").run()
    button(app, "Inspect assembly").click().run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["12", "2", "0", "18"]


@pytest.mark.parametrize("mode", [None, "true", "invalid"])
def test_hosted_app_has_samples_and_four_file_uploads_without_server_folder_access(
    monkeypatch, mode
):
    if mode is None:
        monkeypatch.delenv("VIZEXPERTS_DEMO_MODE", raising=False)
    else:
        monkeypatch.setenv("VIZEXPERTS_DEMO_MODE", mode)
    app = AppTest.from_file(APP, default_timeout=45).run()
    assert not app.exception
    assert not app.text_input
    assert "Local assignment" not in app.radio[0].options
    assert "Generated sample images" in app.info[0].value
    app.selectbox[1].select(APP.parent / "demo/assembly/BG_01_Missing_two_nuts.png").run()
    button(app, "Inspect assembly").click().run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["3", "2", "0", "1"]
    app.radio[0].set_value("Upload four files").run()
    assert not app.exception
    assert len(app.get("file_uploader")) == 4
    assert not app.text_input
    assert not app.metric
    assert button(app, "Inspect assembly").disabled


@pytest.mark.parametrize("action", ["clear", "switch_source"])
def test_clearing_real_uploads_releases_only_the_current_sessions_server_bytes(
    four_uploads, monkeypatch, action
):
    from streamlit.runtime.memory_uploaded_file_manager import MemoryUploadedFileManager
    from streamlit.runtime.uploaded_file_manager import UploadedFileRec

    manager = MemoryUploadedFileManager("/mock/upload")
    monkeypatch.setattr(
        "streamlit.testing.v1.local_script_runner.MemoryUploadedFileManager",
        lambda endpoint: manager,
    )
    manager.add_file(
        "other-session", UploadedFileRec("other", "private.txt", "text/plain", b"private")
    )
    app = AppTest.from_file(APP, default_timeout=45).run()
    app.radio[0].set_value("Upload four files").run()
    for widget, role in zip(app.file_uploader, ["real", "cad", "mask", "mapping"]):
        name, content = four_uploads[role]
        mime = (
            "application/json"
            if role == "mapping"
            else "image/jpeg"
            if role == "real"
            else "image/png"
        )
        widget.set_value((name, content, mime))
    app.run()
    assert not app.exception
    assert len(manager.file_storage["test session id"]) == 4
    button(app, "Inspect assembly").click().run()
    assert not app.exception
    assert app.metric
    if action == "clear":
        button(app, "Clear uploaded files and results").click().run()
        assert all(widget.value is None for widget in app.file_uploader)
    else:
        app.radio[0].set_value("Generated sample").run()
    assert not app.exception
    assert "test session id" not in manager.file_storage
    assert manager.get_files("other-session", ["other"])[0].data == b"private"
    assert not app.metric
    assert not app.get("iframe")
