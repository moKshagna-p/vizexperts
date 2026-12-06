"""Select Router inputs from extracted upstream PCAD archives; no downloads required."""

import argparse
import json
import shutil
from pathlib import Path

from .pcad import CORNERS, PARTS


def prepare_inputs(photos, renders, cad, destination):
    files = {}
    for frame in sorted(base + delta for base in CORNERS for delta in (0, 6, 60, 66)):
        for number in (frame, frame + 1):
            relative = Path("train/good") / f"{number:03}.png"
            files[relative] = photos / relative
        for name in PARTS.values():
            defect = name.replace("connector_", "defect-").replace("_", "-")
            relative = Path("test") / defect / f"{frame:03}.png"
            files[relative] = photos / relative
        files[Path("renders") / f"{frame:03}.png"] = renders / f"render_{frame}.png"
    for name in [*PARTS.values(), "body"]:
        filename = f"2700642_{name}.stl"
        files[Path("cad") / filename] = cad / filename
    for source in files.values():
        if not source.is_file():
            raise FileNotFoundError(f"Required source file is missing: {source}")
    for relative, source in files.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    manifest = {
        "source": "https://github.com/tmdt-buw/pcad-dataset",
        "product": "2700642 Router",
        "files": sorted(str(path) for path in files),
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, help="Extracted own/2700642 directory")
    parser.add_argument("renders", type=Path, help="Extracted 2700642-training/no-defect directory")
    parser.add_argument("cad", type=Path, help="Directory containing the five component STLs")
    parser.add_argument("--output", type=Path, default=Path("data/pcad-router"))
    args = parser.parse_args()
    try:
        manifest = prepare_inputs(args.photos, args.renders, args.cad, args.output)
    except OSError as error:
        parser.exit(1, f"PCAD input preparation failed: {error}\n")
    print(f"Prepared {len(manifest['files'])} inputs in {args.output}")


if __name__ == "__main__":
    main()
