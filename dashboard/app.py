"""Minimal Streamlit operator console for QualityPilot AI."""

from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("QUALITYPILOT_API_URL", "http://localhost:8000")

st.set_page_config(page_title="QualityPilot AI", page_icon="🧪", layout="wide")
st.title("🧪 QualityPilot AI")
st.caption("Industrial visual inspection · quality-manual retrieval · human-approved actions")

with st.sidebar:
    st.subheader("Inspection station")
    st.write("API endpoint")
    st.code(API_URL)
    if st.button("Check API health", use_container_width=True):
        try:
            health = requests.get(f"{API_URL}/health", timeout=5)
            health.raise_for_status()
            st.success(f"API status: {health.json()['status']}")
        except requests.RequestException as exc:
            st.error(f"API unavailable: {exc}")

inspect_tab, history_tab, manual_tab = st.tabs(["New inspection", "Inspection history", "Quality manual assistant"])

with inspect_tab:
    st.subheader("Inspect a component")
    col1, col2 = st.columns(2)
    with col1:
        component_name = st.text_input("Component / part name", value="Machined mounting plate")
        candidate = st.file_uploader("Candidate component image", type=["png", "jpg", "jpeg", "bmp", "webp"])
    with col2:
        reference = st.file_uploader("Golden reference image (optional)", type=["png", "jpg", "jpeg", "bmp", "webp"])
        st.info("When no reference is uploaded, the bundled demo reference image is used. Capture images with a fixed camera and consistent lighting.")
    if st.button("Run AI inspection", type="primary", disabled=candidate is None):
        files = {"image": (candidate.name, candidate.getvalue(), candidate.type or "application/octet-stream")}
        if reference is not None:
            files["reference_image"] = (reference.name, reference.getvalue(), reference.type or "application/octet-stream")
        try:
            response = requests.post(
                f"{API_URL}/api/v1/inspections",
                data={"component_name": component_name},
                files=files,
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            inspection = payload["inspection"]
            status = "Defect / deviation flagged" if inspection["is_defective"] else "No significant deviation"
            st.subheader(status)
            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Anomaly score", f"{inspection['anomaly_score']:.3f}%")
            metric2.metric("Severity", inspection["severity"].upper())
            metric3.metric("Regions", len(inspection["defect_regions"]))
            st.write(inspection["summary"])
            if payload.get("ticket"):
                st.warning(f"Proposed ticket #{payload['ticket']['id']} is pending human approval.")
                st.write(payload["ticket"]["recommended_action"])
            st.markdown(payload["report_markdown"])
            st.download_button(
                "Download inspection report",
                payload["report_markdown"],
                file_name=f"qualitypilot-inspection-{inspection['id']}.md",
                mime="text/markdown",
            )
        except requests.RequestException as exc:
            st.error(f"Inspection request failed: {exc}")
            if getattr(exc, "response", None) is not None:
                st.code(exc.response.text)

with history_tab:
    st.subheader("Recent inspection records")
    if st.button("Refresh inspection history"):
        st.session_state["refresh_history"] = True
    try:
        response = requests.get(f"{API_URL}/api/v1/inspections", timeout=10)
        response.raise_for_status()
        records = response.json()
        if records:
            st.dataframe(
                [
                    {
                        "ID": row["id"],
                        "Component": row["component_name"],
                        "Defect flagged": row["is_defective"],
                        "Anomaly %": row["anomaly_score"],
                        "Severity": row["severity"],
                        "Created": row["created_at"],
                    }
                    for row in records
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No inspections yet. Run your first inspection in the New inspection tab.")
    except requests.RequestException as exc:
        st.error(f"Could not load history: {exc}")

with manual_tab:
    st.subheader("Ask the quality manual")
    question = st.text_area("Question", placeholder="What should the operator do when a surface scratch is detected?")
    if st.button("Search quality procedures", disabled=len(question.strip()) < 3):
        try:
            response = requests.post(
                f"{API_URL}/api/v1/manual/ask",
                json={"question": question, "top_k": 3},
                timeout=20,
            )
            response.raise_for_status()
            answer = response.json()
            st.markdown(answer["answer"])
            st.caption(f"Retrieval mode: {answer['mode']}")
            if answer["sources"]:
                st.write("Retrieved sources")
                st.json(answer["sources"])
        except requests.RequestException as exc:
            st.error(f"Manual search failed: {exc}")
