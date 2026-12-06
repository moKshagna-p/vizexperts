import base64
import hashlib
import html
import io
import json
import os
from collections import Counter
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from streamlit.runtime.scriptrunner import get_script_run_ctx

from vizexperts.inspection import case_file, inspect, load_case, read_image
from vizexperts.report import (
    ARCHITECTURE,
    annotated,
    architecture_image,
    inventory_image,
    report_image,
)
from vizexperts.uploads import uploaded_case

st.set_page_config(page_title="VizExperts | Assembly inspection", layout="wide")
st.title("Assembly inspection")
st.caption(
    "Compare physical parts with the CAD assembly. Inspect the evidence before accepting a result."
)


def inspection_bundle(case, photo, image_name=None):
    result = inspect(case, photo)
    if image_name is not None:
        result.image = image_name
    cad, labels, _, _ = load_case(case)
    real = read_image(photo)
    cad_overlay = annotated(cad, labels, result.parts)
    real_overlay = annotated(
        real,
        labels,
        result.parts if result.cad_to_image is not None else [],
        result.cad_to_image,
        features=result.unmapped_features,
    )
    pdf = io.BytesIO()
    report_image(cad, real, labels, result).save(
        pdf,
        format="PDF",
        save_all=True,
        append_images=[inventory_image(result), architecture_image()],
        resolution=160,
    )
    overlays = []
    for overlay in (cad_overlay, real_overlay):
        image_bytes = io.BytesIO()
        overlay.save(image_bytes, format="PNG")
        # Inline assets stay in the session instead of Streamlit's shared /media store.
        overlays.append(
            "data:image/png;base64," + base64.b64encode(image_bytes.getvalue()).decode()
        )
    return result, *overlays, pdf.getvalue()


def clear_uploads():
    context = get_script_run_ctx()
    if context is not None:
        context.uploaded_file_mgr.remove_session_files(context.session_id)
    st.session_state.pop("inspection", None)
    version = st.session_state.get("upload_version", 0)
    for role in ("real", "cad", "mask", "mapping"):
        st.session_state.pop(f"{role}-{version}", None)
    st.session_state["upload_version"] = version + 1


local_mode = os.environ.get("VIZEXPERTS_DEMO_MODE", "true").lower() == "false"
with st.sidebar:
    st.header("Inspection inputs")
    sources = ["Upload four files", "Generated sample"]
    if local_mode:
        sources.append("Local assignment")
    source = st.radio("Input source", sources, index=2 if local_mode else 1)
    if (
        st.session_state.get("input_source") == "Upload four files"
        and source != "Upload four files"
    ):
        clear_uploads()
    st.session_state["input_source"] = source
    case, photo, files, signature = None, None, None, None
    if source == "Upload four files":
        st.caption("One assembly view. A healthy reference photo is not required.")
        version = st.session_state.get("upload_version", 0)
        uploads = {
            "real": st.file_uploader(
                "Real photograph",
                type=["jpeg", "jpg", "png"],
                key=f"real-{version}",
                max_upload_size=64,
            ),
            "cad": st.file_uploader(
                "CAD render", type=["png"], key=f"cad-{version}", max_upload_size=64
            ),
            "mask": st.file_uploader(
                "Part mask", type=["png", "bmp"], key=f"mask-{version}", max_upload_size=64
            ),
            "mapping": st.file_uploader(
                "Part names to pixel map",
                type=["json"],
                key=f"mapping-{version}",
                max_upload_size=1,
            ),
        }
        if all(upload is not None for upload in uploads.values()):
            files = {role: (upload.name, upload.getvalue()) for role, upload in uploads.items()}
            signature = (
                source,
                tuple(
                    (role, name, hashlib.sha256(content).hexdigest())
                    for role, (name, content) in files.items()
                ),
            )
        st.caption(
            "64 MiB per image, 1 MiB JSON, 100 MiB total; up to 25 megapixels. "
            "Each side must be 32–32766 pixels. "
            "Working files are deleted after processing. Uploads and results stay in this "
            "Streamlit session until cleared or the session expires."
        )
        if st.button("Clear uploaded files and results"):
            clear_uploads()
            st.rerun()
    else:
        root = Path(__file__).resolve().parent / (
            "data" if source == "Local assignment" else "demo"
        )
        mappings = list(root.rglob("0000.json")) + list(root.rglob("*_PartNamesToPixelMap.json"))
        cases = sorted({path.parent for path in mappings})
        if cases:
            case = st.selectbox("Assembly view", cases, format_func=lambda path: path.name)
            photos = sorted(
                set(case.glob("BG*.png"))
                | set(case.glob("*_Real.jpeg"))
                | set(case.glob("*_Real.png"))
                | set(case.glob("*_Real.jpg"))
            )
            if photos:
                photo = st.selectbox("Real image", photos, format_func=lambda path: path.name)
                signature = (source, str(case), str(photo))
        if photo is None:
            st.info("No assembly inputs found. Use Upload four files to inspect your own assembly.")
    run = st.button("Inspect assembly", type="primary", width="stretch", disabled=signature is None)

if st.session_state.get("inspection", (None,))[0] != signature:
    st.session_state.pop("inspection", None)

if source == "Generated sample":
    st.info(
        "Generated sample images demonstrate the workflow. Choose Upload four files to inspect your own inputs."
    )

if run:
    with st.spinner("Checking alignment and part evidence…"):
        try:
            if files is not None:
                with uploaded_case(files) as (directory, real_path):
                    bundle = inspection_bundle(directory, real_path, files["real"][0])
            else:
                bundle = inspection_bundle(case, photo)
            st.session_state["inspection"] = (signature, bundle)
        except (ValueError, OSError, TypeError, KeyError) as error:
            st.session_state.pop("inspection", None)
            st.error(f"Inspection could not run: {error}")

inspection_tab, architecture_tab = st.tabs(["Inspect parts", "Placement and dimensions"])

with inspection_tab:
    saved = st.session_state.get("inspection")
    if not saved:
        st.info("Upload all four files or select a sample, then choose Inspect assembly.")
        if photo is not None:
            col1, col2 = st.columns(2)
            try:
                with col1:
                    st.subheader("CAD reference")
                    st.image(
                        read_image(case_file(case, "_CAD.png", "FG_00.png")),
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
            except (ValueError, OSError) as error:
                st.error(str(error))
    else:
        result, cad_overlay, real_overlay, pdf = saved[1]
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
        left, right = st.columns(2)
        with left:
            st.subheader("CAD reference")
            st.image(
                cad_overlay,
                width="stretch",
                alt="CAD part regions labelled with JSON IDs and inspection status",
            )
        with right:
            st.subheader("Physical assembly")
            st.image(
                real_overlay,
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
                "Four-file inspection verifies CAD outline and silhouette agreement, then checks local boundaries and surface detail. An optional healthy photo adds registration and appearance evidence. New 3D viewpoints need a matching CAD view. Hidden and unlabelled parts require additional views or labels."
            )
        for column, label, content, mime, suffix in zip(
            st.columns(2),
            ["Download inspection PDF", "Download part results"],
            [pdf, json.dumps(result.to_dict(), indent=2).encode()],
            ["application/pdf", "application/json"],
            ["inspection.pdf", "results.json"],
        ):
            with column:
                filename = html.escape(f"{Path(result.image).stem}-{suffix}", quote=True)
                encoded = base64.b64encode(content).decode()
                components.html(
                    "<style>a{display:inline-block;padding:10px 14px;border:1px solid #bac8d3;"
                    "border-radius:6px;font:14px sans-serif;color:#18354c;text-decoration:none}"
                    "a:focus-visible{outline:3px solid #187c7d;outline-offset:2px}</style>"
                    f'<a download="{filename}" href="data:{mime};base64,{encoded}">{label}</a>',
                    height=48,
                )

with architecture_tab:
    st.subheader("From presence checking to measurement")
    st.write(
        "This is the proposed architecture for Problem 2. The current app does not measure physical dimensions."
    )
    for title, body in ARCHITECTURE:
        st.markdown(f"**{title}**")
        st.write(body)
