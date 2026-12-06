import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path

import streamlit as st

from vizexperts.inspection import inspect, load_case, read_image
from vizexperts.report import (
    ARCHITECTURE,
    annotated,
    architecture_image,
    inventory_image,
    report_image,
)

st.set_page_config(page_title="VizExperts | Assembly inspection", layout="wide")
st.title("Assembly inspection")
st.caption(
    "Compare physical parts with the CAD assembly. Inspect the evidence before accepting a result."
)
demo_mode = os.environ.get("VIZEXPERTS_DEMO_MODE", "true").lower() != "false"
if demo_mode:
    st.info(
        "Generated sample images demonstrate the workflow. This hosted demo does not accept uploads."
    )

with st.sidebar:
    st.header("Inspection inputs")
    root = (
        Path(__file__).resolve().parent / "demo"
        if demo_mode
        else Path(st.text_input("Dataset folder", "data"))
    )
    cases = sorted({p.parent for p in root.rglob("0000.json")}) if root.is_dir() else []
    if not cases:
        st.info(
            "Bundled demo inputs are missing. Run: python -m vizexperts.demo"
            if demo_mode
            else "Download the assignment files into data/, preserving the TestCase2 folder."
        )
        st.stop()
    case = st.selectbox(
        "Assembly view", cases, format_func=lambda p: "Front view" if p == root else p.name
    )
    photos = sorted(case.glob("BG*.png"))
    if not photos:
        st.error("This case has no BG*.png photos. Check the dataset folder.")
        st.stop()
    photo = st.selectbox("Real image", photos, format_func=lambda p: p.name)
    uploaded = (
        None
        if demo_mode
        else st.file_uploader("Additional photo of this assembly view", type=["png", "jpg", "jpeg"])
    )
    if uploaded is not None:
        content = uploaded.getvalue()
        upload_directory = root / ".uploads"
        photo = upload_directory / f"{hashlib.sha256(content).hexdigest()}.png"
        try:
            upload_directory.mkdir(exist_ok=True)
            if not photo.exists():
                photo.write_bytes(content)
        except OSError as error:
            st.error(f"Cannot save the local photo. Check available storage: {error}")
            st.stop()
    run = st.button("Inspect assembly", type="primary", width="stretch")
    st.divider()
    st.caption(
        "Generated samples only. No uploads are accepted."
        if demo_mode
        else "Uploaded photos are saved in the dataset's .uploads folder until you delete them."
    )


if run:
    with st.spinner("Checking alignment and part evidence…"):
        try:
            result = inspect(case, photo)
            st.session_state["inspection"] = (str(case), str(photo), result)
        except (ValueError, OSError, TypeError, KeyError) as error:
            st.error(f"Inspection could not run: {error}")
            st.stop()

inspection_tab, architecture_tab = st.tabs(["Inspect parts", "Placement and dimensions"])

with inspection_tab:
    saved = st.session_state.get("inspection")
    if saved and not hasattr(saved[2], "unmapped_features"):
        saved = None
    if not saved or saved[:2] != (str(case), str(photo)):
        st.info("Select a view and photo, then choose Inspect assembly.")
        col1, col2 = st.columns(2)
        try:
            with col1:
                st.subheader("CAD reference")
                st.image(
                    read_image(case / "FG_00.png"),
                    channels="BGR",
                    width="stretch",
                    alt="CAD assembly render",
                )
            with col2:
                st.subheader("Physical assembly")
                st.image(
                    read_image(photo),
                    channels="BGR",
                    width="stretch",
                    alt="Selected physical assembly photograph",
                )
        except ValueError as error:
            st.error(str(error))
    else:
        result = saved[2]
        counts = Counter(part.status for part in result.parts)
        if counts["missing"]:
            st.error(f"{counts['missing']} missing candidate(s). Review the red regions below.")
        elif counts["uncertain"]:
            st.warning("Some parts require review. Check alignment and the highlighted regions.")
        else:
            st.success(
                "Visible parts have supporting evidence. Hidden parts still need another view."
            )
        if result.unmapped_features:
            st.warning(
                f"{len(result.unmapped_features)} visible feature(s) have no CAD part label. Review the U markers."
            )
        for column, status in zip(
            st.columns(4), ["present", "missing", "uncertain", "not_observable"]
        ):
            column.metric(status.replace("_", " ").capitalize(), counts[status])
        cad, labels, _, _ = load_case(case)
        real = read_image(photo)
        left, right = st.columns(2)
        with left:
            st.subheader("CAD reference")
            st.image(
                annotated(cad, labels, result.parts),
                width="stretch",
                alt="CAD part regions labelled with JSON IDs and inspection status",
            )
        with right:
            st.subheader("Physical assembly")
            st.image(
                annotated(
                    real,
                    labels,
                    result.parts if result.cad_to_image is not None else [],
                    result.cad_to_image,
                    features=result.unmapped_features,
                ),
                width="stretch",
                alt="Real image with green present, red missing and amber uncertain regions",
            )
        st.caption(
            "Green: present · Red: missing candidate · Amber: review. Numbers are JSON stencil IDs; U markers have no CAD part identity."
        )
        if result.unmapped_features:
            st.subheader("Visible features without CAD part labels")
            st.dataframe(
                [
                    {"Marker": feature.tag, "Result": "Review", "Reason": feature.reason}
                    for feature in result.unmapped_features
                ],
                hide_index=True,
                width="stretch",
            )
        rows = [
            {
                "ID": p.stencil,
                "Part": p.name,
                "Result": p.status.replace("_", " "),
                "Boundary support": p.boundary_support,
                "Evidence": p.reason,
            }
            for p in result.parts
        ]
        st.subheader("Part inventory")
        st.dataframe(rows, hide_index=True, width="stretch")
        with st.expander("Assumptions and evidence"):
            st.write(f"Casing outline support: {result.alignment_support:.2f}")
            st.write(f"Alignment method: {result.registration_method}")
            if result.registration_inliers:
                st.write(f"Verified registration inliers: {result.registration_inliers}")
            for warning in result.warnings:
                st.write(warning)
            st.write(
                "The detector registers photos to the supplied real reference and normalizes lighting using casing pixels. Validation covers the supplied assembly photos and a separate front-facing Router dataset; it does not establish performance for arbitrary camera views."
            )
        pdf = io.BytesIO()
        report_image(cad, real, labels, result).save(
            pdf,
            format="PDF",
            save_all=True,
            append_images=[inventory_image(result), architecture_image()],
            resolution=160,
        )
        col1, col2 = st.columns(2)
        col1.download_button(
            "Download inspection PDF",
            pdf.getvalue(),
            file_name=f"{photo.stem}-inspection.pdf",
            mime="application/pdf",
        )
        col2.download_button(
            "Download part results",
            json.dumps(result.to_dict(), indent=2),
            file_name=f"{photo.stem}-results.json",
            mime="application/json",
        )

with architecture_tab:
    st.subheader("From presence checking to measurement")
    st.write(
        "This is the proposed architecture for Problem 2. The current app does not measure physical dimensions."
    )
    for title, body in ARCHITECTURE:
        st.markdown(f"**{title}**")
        st.write(body)
