from __future__ import annotations

from typing import Any

import streamlit as st

from pipeline.ui_adapter import run_uploaded_analysis, save_upload


st.set_page_config(page_title="HTA Pipeline", layout="wide")


def main() -> None:
    _style()
    st.markdown("<div class='shell'>", unsafe_allow_html=True)
    _header()

    upload = st.file_uploader("Upload PDF, DOCX, or JSON", type=["pdf", "docx", "json"])
    if upload is None:
        _empty_state()
        st.markdown("</div>", unsafe_allow_html=True)
        return

    file_type = upload.name.rsplit(".", 1)[-1].lower() if "." in upload.name else "unknown"
    _file_summary(upload.name, file_type, upload.size)

    left, right = st.columns([1, 2], gap="large")
    with left:
        mock = st.toggle("Use deterministic mock reasoning", value=True)
        run = st.button("Run HTA Analysis", type="primary", use_container_width=True)

    if run:
        status = st.status("Uploading", expanded=True)
        try:
            saved_path = save_upload(upload.name, upload.getvalue())

            def on_stage(stage: str) -> None:
                status.update(label=stage, state="running", expanded=True)

            result = run_uploaded_analysis(saved_path, use_mock_reasoning=mock, on_stage=on_stage)
        except Exception as exc:  # noqa: BLE001 - Streamlit should surface useful failures.
            status.update(label="Analysis failed", state="error", expanded=True)
            st.error(f"{type(exc).__name__}: {exc}")
            st.caption("Check the uploaded file contract, LanceDB index, and API configuration if using real reasoning.")
            st.markdown("</div>", unsafe_allow_html=True)
            return

        status.update(label="Complete", state="complete", expanded=False)
        _render_results(result)

    st.markdown("</div>", unsafe_allow_html=True)


def _header() -> None:
    st.markdown(
        """
        <section class="hero">
          <div>
            <p class="eyebrow">NICE-style HTA evidence workflow</p>
            <h1>Complete HTA Pipeline</h1>
            <p class="subtle">Ingestion, processing, LanceDB retrieval, EvidencePacket construction, and Workstream 3 reasoning in one review surface.</p>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _empty_state() -> None:
    st.markdown(
        """
        <div class="card">
          <h3>Start with one file</h3>
          <p>Use <code>examples/asset_input.json</code> for the fully structured path, or upload a PDF/DOCX to exercise the real ingestion extractor before retrieval.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _file_summary(name: str, file_type: str, size: int) -> None:
    a, b, c = st.columns(3)
    a.metric("Filename", name)
    b.metric("File type", file_type.upper())
    c.metric("Size", f"{size / 1024:,.1f} KB")


def _render_results(result: Any) -> None:
    packet = result.evidence_packet
    reasoning = result.reasoning_output

    if result.warnings:
        for warning in result.warnings:
            st.info(warning)

    st.subheader("Extracted Asset Information")
    st.json(packet.asset.model_dump(mode="json"))

    q = packet.retrieval_quality
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precedents", q.cases_returned)
    c2.metric("Evidence items", q.passages_returned)
    c3.metric("Hybrid search", q.hybrid_search_status)
    c4.metric("Post-decision excluded", q.excluded_post_decision)

    st.subheader("Retrieved Precedents")
    if packet.precedents:
        st.dataframe(
            [
                {
                    "rank": item.rank,
                    "case_id": item.case_id,
                    "asset": item.asset_name,
                    "recommendation": item.recommendation_class,
                    "score": round(item.final_retrieval_score, 3),
                    "matches": ", ".join(item.matching_features),
                }
                for item in packet.precedents
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning("No precedents were retrieved.")

    st.subheader("Key Evidence")
    for item in packet.retrieved_evidence[:6]:
        with st.container(border=True):
            st.caption(f"{item.case_id} | {item.source.document_type or 'document'} | page {item.source.page_start}")
            st.write(item.text)
            st.caption(f"Drivers: {', '.join(item.driver_tags) or 'none'}")

    with st.expander("Detailed Evidence"):
        st.json([item.model_dump(mode="json") for item in packet.retrieved_evidence])

    with st.expander("Source/Page Provenance"):
        st.json([item.source.model_dump(mode="json") for item in packet.retrieved_evidence])

    st.subheader("Retrieval Warnings")
    if packet.retrieval_warnings:
        for warning in packet.retrieval_warnings:
            st.warning(f"{warning.category}: {warning.message}")
    else:
        st.success("No retrieval warnings.")

    st.subheader("Reasoning Output")
    rec = reasoning.preliminary_recommendation
    st.markdown(f"**Preliminary recommendation:** `{_enum_value(rec.category)}`")
    st.markdown(f"**Confidence:** `{_enum_value(rec.confidence)}`")
    st.write(rec.rationale)
    st.write(reasoning.reasoning_narrative)

    with st.expander("Structured Reasoning Output"):
        st.json(reasoning.model_dump(mode="json"))

    with st.expander("EvidencePacket JSON"):
        st.json(packet.model_dump(mode="json"))


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def _style() -> None:
    st.markdown(
        """
        <style>
        .stApp {
          background:
            radial-gradient(circle at 20% 0%, rgba(70, 132, 153, 0.14), transparent 32rem),
            linear-gradient(180deg, #f7fafb 0%, #eef4f3 100%);
          color: #152624;
        }
        .shell {
          max-width: 1180px;
          margin: 0 auto;
        }
        .hero {
          padding: 2.6rem 0 1.6rem;
          border-bottom: 1px solid rgba(27, 70, 68, 0.14);
          margin-bottom: 1.5rem;
        }
        .eyebrow {
          margin: 0 0 .35rem;
          color: #2f6d6a;
          font-weight: 700;
          text-transform: uppercase;
          font-size: .78rem;
        }
        h1 {
          color: #123c3a;
          font-size: 2.4rem;
          margin: 0;
        }
        .subtle {
          color: #526967;
          max-width: 760px;
          line-height: 1.55;
          margin-top: .7rem;
        }
        .card {
          background: rgba(255, 255, 255, 0.78);
          border: 1px solid rgba(27, 70, 68, 0.14);
          border-radius: 8px;
          padding: 1.25rem 1.4rem;
          box-shadow: 0 18px 50px rgba(31, 68, 66, 0.08);
        }
        div[data-testid="stMetric"] {
          background: rgba(255,255,255,.72);
          border: 1px solid rgba(27, 70, 68, 0.12);
          border-radius: 8px;
          padding: .85rem 1rem;
        }
        .stButton > button {
          border-radius: 8px;
          font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
