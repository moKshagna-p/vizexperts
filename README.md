# VizExperts

Local, CAD-guided assembly inspection. Compare a physical assembly photo with
labelled CAD regions, review per-part evidence, and export PDF, JSON and CSV reports.
The Streamlit app and batch CLI use the same inspection pipeline. No cloud service
or paid API is required.

This is a review-assisted prototype. It checks evidence at expected part locations;
it does not certify that an entire assembly is correct.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from
the repository root:

```sh
uv sync --locked --dev
uv run --frozen streamlit run app.py --server.address 127.0.0.1
```

Python 3.12 and 3.13 are supported. `.python-version` selects 3.12 by default.
The app starts with generated samples from `demo/`. Choose **Upload four files**
to inspect an assignment input set. No healthy reference photo is required.

## Hosted app

Open [VizExperts Assembly Inspection](https://vizexperts.streamlit.app/).

1. Choose **Upload four files**.
2. Select the Real photograph, CAD render, part mask, and part mapping JSON.
3. Choose **Inspect assembly** and review both overlays and the complete inventory.
4. Download the inspection PDF and part results. The second tab contains the
   high-level architecture for Problem 2.
5. Choose **Clear uploaded files and results** when finished.

The default generated example `BG_01_Missing_two_nuts.png` produces three present,
two missing candidates and one hidden part. Generated examples demonstrate the
workflow; they do not establish accuracy on real assemblies. Their provenance is
in [demo/README.md](demo/README.md).

Working upload files use a private temporary directory and are removed after
processing. Uploaded bytes and results belong to the current Streamlit session;
Clear and switching away from uploads release completed server uploads. Result
images and downloads travel inline to that browser rather than through a shared
media URL. There is no user-editable server-folder path or persistent upload folder.
Clearing while an upload is still in flight has not been tested; allow uploads to
finish before clearing. This prototype does not provide account-level access control.

The existing Community Cloud deployment uses repository `moKshagna-p/vizexperts`,
branch `feat/cad-inspection`, entrypoint `app.py`, and Python **3.12**. Keep the
normal environment settings; no secrets or private dataset files are needed.
The locked dependencies are in `pyproject.toml` and `uv.lock`.

For a local shortcut to cases already under the repository's `data/` directory:

```sh
VIZEXPERTS_DEMO_MODE=false uv run --frozen streamlit run app.py --server.address 127.0.0.1
```

Only the exact value `false` (case insensitive) exposes **Local assignment**.
Keep this option off on shared hosts to avoid displaying any server-side dataset.

## Four-file input contract

| Role | Assignment filename | Original supplied filename |
| --- | --- | --- |
| Real photograph | `<case>_Real.jpeg` | `BG_00.png` or `BG_00_TestImage*.png` |
| CAD render | `<case>_CAD.png` | `FG_00.png` |
| Part mask | `<case>_Mask.png` | `Mask_00_00.bmp` |
| Part mapping | `<case>_PartNamesToPixelMap.json` | `0000.json` |

Uploads assign each file an explicit role, so both naming schemes work. Local
and CLI cases support the assignment suffixes and the legacy names. Use one CAD,
one mask and one mapping per case directory. The supplied mapping schema is:

```json
{
  "Mask_00_00.bmp": [
    {"Name": "Casing", "StencilValue": 1},
    {"Name": "Front bolt", "StencilValue": 2}
  ]
}
```

Mask IDs must be unique integers from 1 to 255; 0 is background. Names must be
unique and nonempty. The mask can contain grayscale IDs or IDs in its red channel.
It must exactly match the CAD dimensions. A mapping mask name must not contain a
path. The loader reports a warning when it resolves a supplied mask under a
different name, including the original TestCase2 filename mismatch.

Limits: 64 MiB per image, 1 MiB JSON, and 100 MiB total. Image sides must be
32–32766 pixels with at most 25 megapixels. Photos and CAD must decode as 8-bit
RGB/RGBA. The uploader accepts JPEG/PNG photos, PNG CAD renders, and PNG/BMP masks.

The four-file path verifies CAD outline and overlapping assembly contours before
checking local boundaries and surface evidence. CAD colours are not treated as
physical paint or material colours. If direct alignment fails, feature matching
attempts a CAD-to-photo homography; unverified geometry stays in review.

For legacy reference-assisted callers, a separate matching `BG_00.png` can improve
registration and supply normal appearance evidence. The query is never used as
its own healthy reference. Lighting correction in that optional path uses the
largest foreground CAD region as a stable casing datum. New 3D viewpoints need a
corresponding CAD view and mask; a homography cannot recover unseen 3D surfaces.

## Inspect and export

```sh
# Inspect a directory containing only one four-file case.
uv run --frozen vizexperts /path/to/case --output outputs/assignment

# Inspect a specific photo against one case.
uv run --frozen vizexperts /path/to/case --image /path/to/photo.jpg --output outputs/photo
```

Without `--image`, the CLI finds `BG*.png` and `*_Real.jpeg`, `*_Real.jpg`,
`*_Real.png` photos recursively in case directories. It writes `submission.pdf`,
`summary.json`, and a numbered directory per photo with CAD/Real overlays,
`report.png`, `results.json`, and `parts.csv`. The PDF includes every JSON part and
the Problem 2 architecture. Use a new output directory to retain earlier runs.

Result meanings:

- `present`: supporting evidence at the expected location.
- `missing`: missing candidate; displacement or occlusion can give the same evidence.
- `uncertain`: conflicting evidence, failed alignment, cropping or lost exposure.
- `not_observable`: no usable CAD region in this view; another view is needed.
- `U` markers: visible differences without an individual CAD part identity.

Hidden or unlabelled parts cannot be assigned invented present/absent decisions.
Evidence scores are heuristic values, not calibrated probabilities. These results
require visual review and do not certify complete assembly correctness.

## Submission checklist

1. Run the app with the actual assignment files and inspect the highlighted regions.
2. Capture the CAD/Real overlays, part inventory, and Problem 2 architecture tab.
3. Attach the output screenshots and, where requested, the inspection PDF or source.
4. Use the hosted app link above and provide repository access if sharing this
   private repository with an evaluator. A private GitHub URL alone does not grant access.
5. Submit through the assignment's Google Form only after reviewing its fields and
   attachments. Preparing these artifacts does not submit the form.

The prepared local package is `outputs/vizexperts-assignment-submission.zip`,
including `screenshots/`, all five actual-input reports, `submission.pdf`, source
hashes, verification details, and `source-code.zip`. Input data and output artifacts
are intentionally excluded from Git; attach the prepared files separately.

## Tests and synthetic stress evaluation

```sh
uv run --frozen ruff check .
uv run --frozen pytest -q -rs
uv run --frozen vizexperts-benchmark data --output outputs/stress
```

Tests generate small assembly fixtures for the classifier, registration, UI and
CLI. They run without downloading datasets. Assignment-specific tests run when
`data/0000.json` exists and otherwise report skips. GitHub Actions runs lint and
tests on Python 3.12 and 3.13 without private data.

The stress benchmark requires all five assignment photos above. It applies 13
fixed angle/lighting profiles and writes `benchmark.json`, including source hashes,
per-part predictions, false-present/false-missing counts and review counts.
`--split development`, `--split validation` and `--split confirmation` select
profile groups; these groups share source photos and are not independent captures.
Review decisions remain unresolved and do not count as correct.

## Independent PCAD Router evaluation

Source: [PCAD dataset](https://github.com/tmdt-buw/pcad-dataset), product **2700642
Router**. Obtain and extract the upstream real-photo, synthetic-render and raw CAD
archives under the dataset's terms. Then select the supported inputs:

```sh
uv run --frozen python -m vizexperts.prepare_pcad \
  /path/to/own/2700642 \
  /path/to/pcad-dataset-synthetic/2700642-training/no-defect \
  /path/to/router-component-stls \
  --output data/pcad-router
```

The CAD directory must contain `2700642_body.stl` and
`2700642_connector_bottom_left.stl`, `2700642_connector_bottom_right.stl`,
`2700642_connector_top_left.stl`, `2700642_connector_top_right.stl`.
The helper selects 117 files, renames upstream `render_N.png` files to zero-padded
render filenames, and records a manifest. It does not copy ground-truth masks.
No private scripts, archive indexes or `.codex/` files are needed.

```sh
uv run --frozen python -m vizexperts.pcad data/pcad-router \
  --split development --output outputs/pcad-development
uv run --frozen python -m vizexperts.pcad data/pcad-router \
  --split heldout --output outputs/pcad-heldout
```

Each run projects the component STLs and calibrates the projection against normal
reference photos. It generates ordinary app cases under `data/pcad-router/projected/`
and a `comparison-<split>.json` report with three separate result sets:

- `baseline`: frozen component decision policy before colour evidence.
- `improved`: current component classifier with photo registration.
- `full_pipeline`: the actual app inspection, including outline, exposure and
  visibility checks. This is the result to use when assessing the app itself.

The current approximate Router projections fail the full app's outline checks for
most photos. Component-classifier scores do not establish end-to-end reliability.
The evaluator preserves these failures as review decisions instead of relaxing
the checks. Per-photo reasons and source hashes are included in the report.
The selected front-facing views do not validate arbitrary camera poses or other
assemblies. Reference calibration uses normal photos; defect labels are used
only for scoring.

## Placement, dimensions and complete assembly coverage

The app's second tab and report contain an architecture proposal for placement
and dimensional inspection. Working physical measurements are not implemented:
the assignment photos have no verified physical scale, camera calibration or
engineering tolerances. The approximate Router camera fit is not a metrology
reference. Reporting millimetres from those inputs would imply unsupported accuracy.

Implementation needs calibrated camera intrinsics and distortion correction,
CAD geometry and part IDs, physical units, tolerances, datum-based registration,
visibility checks, and measurement validation against known dimensions. Depth or
thickness needs multiple calibrated views, stereo or a depth sensor. The proposal
in `src/vizexperts/report.py` describes these steps.

Complete assembly verification also needs labelled CAD regions and corresponding
photos for currently hidden or unlabelled parts. The current app keeps those
cases visible as `not_observable` or `U` review markers rather than assigning
unsupported identities or claiming they passed inspection.
