import json
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from vizexperts.inspection import inspect
from vizexperts.uploads import uploaded_case


def test_upload_is_inspectable_and_working_files_are_private_and_removed(four_uploads):
    with uploaded_case(four_uploads) as (directory, photo):
        assert directory.stat().st_mode & 0o077 == 0
        assert len(list(directory.iterdir())) == 4
        assert not (directory / "BG_00.png").exists()
        result = inspect(directory, photo)
        assert [p.status for p in result.parts] == ["present", "missing", "not_observable"]
    assert not directory.exists()


def test_sessions_with_identical_filenames_have_separate_working_files(four_uploads):
    second = dict(four_uploads)
    second["real"] = ("assembly_Real.jpeg", four_uploads["cad"][1])
    with uploaded_case(four_uploads) as (first_dir, first_photo):
        with uploaded_case(second) as (second_dir, second_photo):
            assert first_dir != second_dir
            assert first_photo.read_bytes() != second_photo.read_bytes()
        assert first_photo.exists()
        assert not second_dir.exists()
    assert not first_dir.exists()


def test_working_files_are_removed_even_when_inspection_fails(four_uploads):
    with pytest.raises(RuntimeError), uploaded_case(four_uploads) as (directory, _):
        raise RuntimeError("failed inspection")
    assert not directory.exists()


@pytest.mark.parametrize(
    "name", ["../outside.png", "/tmp/outside.png", r"..\outside.png", "\x00.png"]
)
def test_upload_names_cannot_escape_the_working_directory(four_uploads, name):
    four_uploads["cad"] = name, four_uploads["cad"][1]
    with pytest.raises(ValueError, match="filenames"), uploaded_case(four_uploads):
        pytest.fail("Invalid filename accepted")


@pytest.mark.parametrize("declared", ["../outside.png", "/tmp/outside.png", r"..\outside.png"])
def test_json_mask_paths_are_rejected(four_uploads, declared):
    mapping = {declared: [{"Name": "Part", "StencilValue": 1}]}
    four_uploads["mapping"] = "parts.json", json.dumps(mapping).encode()
    with pytest.raises(ValueError, match="filename"), uploaded_case(four_uploads):
        pytest.fail("Invalid mask path accepted")


def test_mapping_cannot_substitute_the_real_image_for_the_uploaded_mask(four_uploads):
    mapping = json.loads(four_uploads["mapping"][1])
    four_uploads["mapping"] = (
        "parts.json",
        json.dumps({"assembly_Real.jpeg": next(iter(mapping.values()))}).encode(),
    )
    with uploaded_case(four_uploads) as (directory, photo):
        result = inspect(directory, photo)
        assert result.parts[1].status == "missing"
        assert any("using supplied assembly_Mask.png" in warning for warning in result.warnings)


@pytest.mark.parametrize(
    "role,content", [("real", b"not an image"), ("mapping", b"{invalid"), ("mapping", b"\xff")]
)
def test_invalid_file_contents_are_rejected(four_uploads, role, content):
    four_uploads[role] = four_uploads[role][0], content
    with pytest.raises(ValueError), uploaded_case(four_uploads):
        pytest.fail("Invalid contents accepted")


def test_missing_role_is_rejected(four_uploads):
    del four_uploads["cad"]
    with pytest.raises(ValueError, match="all four"), uploaded_case(four_uploads):
        pytest.fail("Incomplete case accepted")


def test_upload_byte_limits_are_checked(four_uploads, monkeypatch):
    monkeypatch.setattr("vizexperts.uploads.MAX_FILE_BYTES", 10)
    with pytest.raises(ValueError, match="at most"), uploaded_case(four_uploads):
        pytest.fail("Oversized image accepted")
    monkeypatch.setattr("vizexperts.uploads.MAX_TOTAL_BYTES", 10)
    with pytest.raises(ValueError, match="total"), uploaded_case(four_uploads):
        pytest.fail("Oversized set accepted")


def test_json_size_limit_is_checked(four_uploads):
    four_uploads["mapping"] = "parts.json", b" " * (1024 * 1024 + 1)
    with pytest.raises(ValueError, match="Mapping"), uploaded_case(four_uploads):
        pytest.fail("Oversized JSON accepted")


def test_pixel_limit_is_checked_before_decoding_pixels(four_uploads):
    content = bytearray(four_uploads["cad"][1])
    content[16:24] = struct.pack(">II", 6000, 5000)
    content[29:33] = struct.pack(">I", zlib.crc32(content[12:29]))
    four_uploads["cad"] = "cad.png", bytes(content)
    with pytest.raises(ValueError, match="25 megapixels"), uploaded_case(four_uploads):
        pytest.fail("Oversized dimensions accepted")


def test_mask_dimensions_and_ids_are_validated(four_uploads):
    _, encoded = cv2.imencode(".png", np.ones((32, 32), np.uint8))
    four_uploads["mask"] = "mask.png", encoded.tobytes()
    with pytest.raises(ValueError, match="dimensions"), uploaded_case(four_uploads):
        pytest.fail("Mismatched mask accepted")


def test_deeply_nested_json_has_a_validation_error(four_uploads):
    four_uploads["mapping"] = "parts.json", b"[" * 2000 + b"0" + b"]" * 2000
    with (
        pytest.raises(ValueError, match="mapping JSON|nested too deeply"),
        uploaded_case(four_uploads),
    ):
        pytest.fail("Deeply nested JSON accepted")


DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "0000.json").is_file(), reason="Assignment images stay local")
@pytest.mark.parametrize(
    "case,image,missing",
    [
        ("", "BG_00.png", set()),
        ("", "BG_00_TestImage.png", {10, 24}),
        ("", "BG_00_TestImage2.png", set()),
        ("", "BG_00_TestImage3.png", {25}),
        ("TestCase2", "BG_00.png", {30, 31}),
    ],
)
def test_actual_assignment_works_with_only_the_four_uploaded_files(case, image, missing):
    directory = DATA / case
    files = {
        role: (name, (directory / name).read_bytes())
        for role, name in [
            ("real", image),
            ("cad", "FG_00.png"),
            ("mask", "Mask_00_00.bmp"),
            ("mapping", "0000.json"),
        ]
    }
    with uploaded_case(files) as (folder, photo):
        result = inspect(folder, photo)
    assert result.cad_to_image is not None
    assert len(result.parts) == 32
    assert {p.stencil for p in result.parts if p.status == "missing"} == missing
    assert not any(p.status == "uncertain" for p in result.parts)
    assert any(p.status == "not_observable" for p in result.parts)


@pytest.mark.parametrize("role", ["real", "cad", "mask"])
@pytest.mark.parametrize("dimensions", [(100000, 32), (32, 100000)])
def test_extreme_sides_are_rejected_before_pixel_decoding(four_uploads, role, dimensions):
    content = bytearray(four_uploads["cad"][1])
    content[16:24] = struct.pack(">II", *dimensions)
    content[29:33] = struct.pack(">I", zlib.crc32(content[12:29]))
    four_uploads[role] = "wide.png", bytes(content)
    with pytest.raises(ValueError, match="32766"), uploaded_case(four_uploads):
        pytest.fail("Extreme image dimensions accepted")
