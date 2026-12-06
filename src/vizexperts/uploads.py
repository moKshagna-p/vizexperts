"""Validate a four-file upload and discard its private working directory after use."""

import io
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, UnidentifiedImageError

from .inspection import MAX_IMAGE_SIDE, load_case, read_image

MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024
UPLOAD_NAMES = {
    "real": "assembly_Real.jpeg",
    "cad": "assembly_CAD.png",
    "mask": "assembly_Mask.png",
    "mapping": "assembly_PartNamesToPixelMap.json",
}


@contextmanager
def uploaded_case(files: dict[str, tuple[str, bytes]]):
    """Accept explicit roles; never use client filenames or JSON paths as disk destinations."""
    if set(files) != set(UPLOAD_NAMES):
        raise ValueError("Upload all four files: Real, CAD, Mask and part mapping JSON")
    if sum(len(content) for _, content in files.values()) > MAX_TOTAL_BYTES:
        raise ValueError("The four files must total at most 100 MiB")
    for role, (name, content) in files.items():
        if not name or name in {".", ".."} or any(char in name for char in "/\\\x00"):
            raise ValueError("Upload filenames must not include paths")
        limit = 1024 * 1024 if role == "mapping" else MAX_FILE_BYTES
        if not content or len(content) > limit:
            raise ValueError(
                f"{role.capitalize()} must be nonempty and at most {limit // 1024} KiB"
            )
        if role == "mapping":
            continue
        try:
            with Image.open(io.BytesIO(content)) as image:
                allowed = {"PNG", "BMP"} if role == "mask" else {"PNG", "JPEG"}
                if image.format not in allowed or getattr(image, "n_frames", 1) != 1:
                    raise ValueError(f"Unsupported {role} image format")
                if min(image.size) < 32 or image.width * image.height > 25_000_000:
                    raise ValueError(
                        "Images must be at least 32 pixels per side and at most 25 megapixels"
                    )
                if max(image.size) > MAX_IMAGE_SIDE:
                    raise ValueError(f"Image sides must be at most {MAX_IMAGE_SIDE} pixels")
                image.verify()
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
            raise ValueError(f"Cannot decode {role} image") from error
    with TemporaryDirectory(prefix="vizexperts-") as temporary:
        directory = Path(temporary)
        for role, (_, content) in files.items():
            (directory / UPLOAD_NAMES[role]).write_bytes(content)
        load_case(directory)
        photo = directory / UPLOAD_NAMES["real"]
        read_image(photo)
        yield directory, photo
