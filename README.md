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
The command above binds to `127.0.0.1`. By default, the app runs a read-only demo
using generated images bundled under `demo/`. Dataset-folder editing and uploads
are disabled, even when private assignment data exists on the server.

To inspect private assignment files on your own computer, explicitly enable local
inspection mode and keep the loopback address:

```sh
VIZEXPERTS_DEMO_MODE=false uv run --frozen streamlit run app.py --server.address 127.0.0.1
```

Only the exact value `false` (case insensitive) enables local inspection mode.
Do not enable it on a shared or public host. In local inspection mode, uploads are
stored in the selected dataset's `.uploads/` folder until manually deleted.

## Streamlit Community Cloud

The hosted demo uses generated samples and accepts no uploads. It does not need
the ignored `data/`, `outputs/` or `.codex/` directories, and it uses no paid API.
The sample provenance and regeneration command are in [demo/README.md](demo/README.md).

After the tested revision has been pushed to GitHub:

1. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/).
2. Select repository `moKshagna-p/vizexperts`, branch `feat/cad-inspection`, and
   entrypoint `app.py`. The repository is private, so authorize the account's
   repository access if Streamlit requires it.
3. Select Python **3.12** in Advanced settings. Keep the default demo mode;
   no secrets are required. The repository includes `pyproject.toml` and `uv.lock`
   for dependency installation.
4. Deploy, then select `BG_01_Missing_two_nuts.png` and choose **Inspect assembly**.
   The expected results are three present, two missing candidates and one hidden
   part. PDF and JSON downloads are available. The dim-lighting and alignment-review
   examples demonstrate the other supported paths.

Keep uploads and folder editing disabled in the hosted app. Enabling uploads for
multiple users needs a separate privacy and resource-isolation review. Synthetic
demo results do not establish accuracy on physical assemblies.

## Assembly inputs

The assignment dataset is not distributed with this repository. Obtain the
original assignment files and preserve this layout:

```text
data/
  0000.json
  FG_00.png
  Mask_00_00.bmp
  BG_00.png
  BG_00_TestImage.png
  BG_00_TestImage2.png
  BG_00_TestImage3.png
  TestCase2/
    0000.json
    FG_00.png
    Mask_00_00.bmp
    BG_00.png
```

Each view needs a CAD render (`FG_00.png`), a real reference photo at the matching
CAD pose (`BG_00.png`), a part mask, and one JSON mapping. The mapping format is:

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
It must have exactly the CAD render's dimensions. Use a filename without a path
in the mapping. For the original assignment's filename mismatch, the loader falls
back to `Mask_00_00.bmp` and records a warning.

Photos must be 8-bit RGB/RGBA images, at least 32 pixels on each side and at most
25 megapixels. Additional PNG/JPEG photos can be uploaded in local inspection mode or passed to
the CLI. They must show geometrically comparable surfaces; new 3D viewpoints
need their own CAD view, mask and reference. Uploaded photos are retained under
the selected dataset folder's `.uploads/` directory until manually removed.

## Inspect and export

```sh
# Inspect all BG*.png photos in every case below data/.
uv run --frozen vizexperts data --output outputs/assignment

# Inspect another photo against one case.
uv run --frozen vizexperts data --image /path/to/photo.jpg --output outputs/photo
```

The CLI writes `submission.pdf`, `summary.json`, and a numbered directory per
photo containing annotated CAD/photo images, `report.png`, `results.json` and
`parts.csv`. The app offers PDF and JSON downloads. Rerunning into the same output
directory replaces files with matching names; use a new directory to retain a run.

Result meanings:

- `present`: supporting evidence at the expected location.
- `missing`: missing candidate; displacement, occlusion or the wrong colour can
  produce the same evidence and require review.
- `uncertain`: conflicting evidence, failed alignment, cropping or lost exposure.
- `not_observable`: no usable CAD region in this view; another view is needed.
- `U` markers: visible differences without an individual CAD part identity.

Evidence scores are heuristic values, not calibrated probabilities. A boundary
alone cannot establish presence when expected surface detail has disappeared.
Lighting correction uses the largest foreground CAD region as the stable casing
datum and excludes the other parts. Assemblies without a stable casing as their
largest region need explicit calibration regions before this assumption can be
used safely.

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
