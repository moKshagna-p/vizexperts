import argparse
import json
from collections import Counter
from pathlib import Path

from .inspection import inspect
from .report import architecture_image, export, inventory_image


def main():
    parser = argparse.ArgumentParser(description="Inspect CAD-guided part presence locally")
    parser.add_argument("directory", type=Path, help="Dataset folder containing case inputs")
    parser.add_argument(
        "--image", type=Path, help="One photo; otherwise inspect BG*.png and *_Real images recursively"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.image:
        jobs = [(args.directory, args.image)]
    else:
        mappings = set(args.directory.rglob("0000.json")) | set(
            args.directory.rglob("*_PartNamesToPixelMap.json")
        )
        jobs = [
            (p.parent, photo)
            for p in sorted(mappings)
            for photo in sorted(
                set(p.parent.glob("BG*.png"))
                | set(p.parent.glob("*_Real.jpeg"))
                | set(p.parent.glob("*_Real.jpg"))
                | set(p.parent.glob("*_Real.png"))
            )
        ]
    if not jobs:
        parser.error("No cases found. Download the dataset into the supplied directory first.")
    pages, summary = [], []
    try:
        for index, (case, photo) in enumerate(jobs, 1):
            result = inspect(case, photo)
            pages.append(export(case, photo, result, args.output / f"{index:02d}-{photo.stem}"))
            pages.append(inventory_image(result))
            counts = dict(Counter(part.status for part in result.parts))
            summary.append(
                {
                    "case": str(case),
                    "image": photo.name,
                    "counts": counts,
                    "alignment_support": result.alignment_support,
                }
            )
            print(photo.name, json.dumps(counts), flush=True)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"Inspection failed: {error}\n")
    pages.append(architecture_image())
    pages[0].save(
        args.output / "submission.pdf", save_all=True, append_images=pages[1:], resolution=160
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {len(jobs)} inspections and architecture to {args.output / 'submission.pdf'}")


if __name__ == "__main__":
    main()
