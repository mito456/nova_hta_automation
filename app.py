"""Streamlit demo UI for the HTA pipeline.

One screen, top-to-bottom, following the four pipeline stages:

    Evidence  ->  Deterministic Precedent  ->  LLM Reasoning  ->  Independent Verification

This module is presentation only. It reads the objects returned by
``pipeline.ui_adapter.run_uploaded_analysis`` and never touches WS2/WS3/WS4
logic, schemas or pipeline contracts.
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from pipeline.ui_adapter import run_uploaded_analysis, save_upload

st.set_page_config(page_title="HTA Decision Support", page_icon="🔬", layout="wide")

STAGES = ["Evidence", "Deterministic Precedent", "LLM Reasoning", "Independent Verification"]

# overall verification status -> (label, css suffix, icon)
_STATUS_META = {
    "verified": ("VERIFIED", "ok", "✓"),
    "needs_revision": ("NEEDS REVISION", "warn", "▲"),
    "failed": ("FAILED", "bad", "✕"),
}
# per-claim support level -> (short label, badge kind)
_SUPPORT_META = {
    "verified": ("Verified", "green"),
    "partially_supported": ("Partial", "amber"),
    "unsupported": ("Unsupported", "red"),
    "contradicted": ("Contradicted", "red"),
    "unverifiable": ("Unverifiable", "muted"),
}
_SUPPORT_ORDER = ["contradicted", "unsupported", "unverifiable", "partially_supported", "verified"]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    _style()
    st.markdown("<div class='shell'>", unsafe_allow_html=True)
    _header()

    upload = st.file_uploader(
        "Company submission — PDF, DOCX, or a structured JSON asset profile",
        type=["pdf", "docx", "json"],
    )

    ctrl_l, ctrl_r = st.columns([3, 2], gap="large", vertical_alignment="center")
    with ctrl_l:
        mock = st.toggle("Offline mode — deterministic mock, no API calls", value=True)
    with ctrl_r:
        run = st.button(
            "Run analysis", type="primary", use_container_width=True, disabled=upload is None
        )

    if upload is not None:
        st.caption(
            f"📄 {upload.name} · {(upload.name.rsplit('.', 1)[-1] or '?').upper()} · {upload.size / 1024:,.1f} KB"
        )

    _pipeline_indicator(0)

    if upload is None:
        _landing()
        st.markdown("</div>", unsafe_allow_html=True)
        return

    if run:
        status = st.status("Starting analysis…", expanded=True)
        try:
            saved_path = save_upload(upload.name, upload.getvalue())

            def on_stage(stage: str) -> None:
                status.update(label=stage, state="running", expanded=True)

            result = run_uploaded_analysis(saved_path, use_mock_reasoning=mock, on_stage=on_stage)
        except Exception as exc:  # noqa: BLE001 - surface failures to the demo operator
            status.update(label="Analysis failed", state="error", expanded=True)
            st.error(f"{type(exc).__name__}: {exc}")
            st.caption(
                "Check the upload contract, the LanceDB index, and — outside offline mode — the API key."
            )
            st.markdown("</div>", unsafe_allow_html=True)
            return

        status.update(label="Analysis complete", state="complete", expanded=False)
        _render_results(result)

    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Header / chrome
# ---------------------------------------------------------------------------

def _header() -> None:
    st.markdown(
        """
        <header class="hero">
          <p class="eyebrow">NICE-style Health Technology Assessment</p>
          <h1>HTA Decision Support</h1>
          <p class="sub">Retrieval-grounded appraisal reasoning with an independent verification layer.</p>
        </header>
        """,
        unsafe_allow_html=True,
    )


def _pipeline_indicator(done_through: int) -> None:
    nodes = ""
    for i, name in enumerate(STAGES, 1):
        state = "done" if i <= done_through else "todo"
        badge = "✓" if state == "done" else str(i)
        nodes += (
            f"<div class='pnode {state}'>"
            f"<span class='pn-dot'>{badge}</span><span class='pn-name'>{name}</span></div>"
        )
        if i < len(STAGES):
            nodes += f"<div class='pconn {state}'></div>"
    st.markdown(f"<div class='pipeline'>{nodes}</div>", unsafe_allow_html=True)


def _landing() -> None:
    st.markdown(
        """
        <div class="panel landing">
          <h3>What this does</h3>
          <ol>
            <li><b>Evidence</b> — retrieves comparable NICE precedents and passages from the knowledge base.</li>
            <li><b>Deterministic Precedent</b> — picks the closest precedent in code (authoritative).</li>
            <li><b>LLM Reasoning</b> — a preliminary, independent read: drivers, gaps, restrictions, a recommendation.</li>
            <li><b>Independent Verification</b> — a separate critic checks every claim against the evidence.</li>
          </ol>
          <p class="muted">Start with <code>examples/asset_input.json</code>. Offline mode runs the whole chain with no API key.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def _render_results(result: Any) -> None:
    packet = result.evidence_packet
    reasoning = result.reasoning_output
    verification = result.verification_output

    _pipeline_indicator(4)
    for note in result.warnings:
        st.caption(f"ℹ️ {note}")

    _verdict(reasoning, verification)

    _stage_header(1, "Evidence", "Comparable precedents and passages retrieved from the knowledge base", "retrieved", "blue")
    _evidence_section(packet)
    _connector()

    _stage_header(2, "Deterministic Precedent", "Closest historical NICE precedent — selected in code, not by the LLM", "authoritative", "blue")
    _precedent_section(reasoning.precedent_comparison)
    _connector()

    _stage_header(3, "LLM Reasoning", "Preliminary independent review — its call may differ from the precedent", "preliminary · LLM", "amber")
    _reasoning_section(reasoning)

    _safety_divider()
    _stage_header(4, "Independent Verification", "A separate critic auditing the reasoning above against the evidence", "safety layer", "violet")
    _verification_section(verification)

    _raw_data(packet, reasoning, verification)


def _verdict(reasoning: Any, verification: Any) -> None:
    rec = reasoning.preliminary_recommendation
    status = _enum(verification.overall_status)
    label, cls, icon = _STATUS_META.get(status, (status.upper(), "muted", "?"))
    counts = verification.support_level_counts or {}
    n_claims = sum(counts.values())
    n_crit = len(verification.critical_issues)
    summary = html.escape(verification.verification_summary or "")

    st.markdown(
        f"""
        <div class="verdict verdict-{cls}">
          <div class="verdict-flag"><span class="vf-icon">{icon}</span><span class="vf-label">{label}</span></div>
          <div class="verdict-summary">{summary}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tally = "".join(
        f"<span class='mini badge-{_SUPPORT_META[k][1]}'>{counts.get(k, 0)} {_SUPPORT_META[k][0]}</span>"
        for k in _SUPPORT_ORDER
        if counts.get(k, 0)
    ) or "<span class='muted'>no claim checks</span>"

    crit_cls = "bad" if n_crit else "ok"
    crit_note = "must be resolved before use" if n_crit else "none flagged"

    st.markdown(
        f"""
        <div class="vgrid">
          <div class="vcard">
            <span class="vk">Preliminary recommendation</span>
            <span class="vv">{_humanize(rec.category)}</span>
            <span class="vs">Confidence · {_humanize(rec.confidence)}</span>
          </div>
          <div class="vcard">
            <span class="vk">Claim checks ({n_claims})</span>
            <span class="vv-mini">{tally}</span>
          </div>
          <div class="vcard accent-{crit_cls}">
            <span class="vk">Critical issues</span>
            <span class="vv">{n_crit}</span>
            <span class="vs">{crit_note}</span>
          </div>
        </div>
        <p class="disclaimer">{html.escape(rec.disclaimer)}</p>
        """,
        unsafe_allow_html=True,
    )


# ---- Stage 1: Evidence ----------------------------------------------------

def _evidence_section(packet: Any) -> None:
    _key_params(packet.asset)

    q = packet.retrieval_quality
    chips = [
        ("Precedents", q.cases_returned),
        ("Passages", q.passages_returned),
        ("Hybrid search", q.hybrid_search_status),
        ("Post-decision excluded", q.excluded_post_decision),
    ]
    st.markdown(
        "<div class='chiprow'>"
        + "".join(f"<span class='statchip'><b>{v}</b> {k}</span>" for k, v in chips)
        + "</div>",
        unsafe_allow_html=True,
    )

    if packet.retrieval_warnings:
        st.markdown("<div class='sub-h'>Retrieval warnings</div>", unsafe_allow_html=True)
        for w in packet.retrieval_warnings:
            st.markdown(
                f"<div class='warnline'>⚠ <b>{_humanize(w.category)}</b> — {html.escape(w.message)}</div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div class='sub-h'>Cited evidence</div>", unsafe_allow_html=True)
    if not packet.retrieved_evidence:
        st.markdown("<div class='warnline'>No evidence passages were retrieved.</div>", unsafe_allow_html=True)
    for item in packet.retrieved_evidence[:6]:
        src = item.source
        meta = "".join(
            _badge(x, k)
            for x, k in (
                (item.case_id, "blue"),
                (item.chunk_id, "mono"),
                (f"p.{src.page_start}" if src.page_start is not None else None, "muted"),
                (src.source_role or src.document_type, "muted"),
            )
            if x
        )
        tags = "".join(f"<span class='drv'>{html.escape(t)}</span>" for t in item.driver_tags)
        st.markdown(
            f"<div class='ecard'><div class='ecard-h'>{meta}</div>"
            f"<div class='ecard-b'>{html.escape(item.text)}</div>"
            + (f"<div class='ecard-f'>{tags}</div>" if tags else "")
            + "</div>",
            unsafe_allow_html=True,
        )

    if packet.precedents:
        rows = "".join(
            f"<tr><td>{p.rank}</td><td class='mono'>{p.case_id}</td><td>{html.escape(p.asset_name or '—')}</td>"
            f"<td>{_humanize(p.recommendation_class)}</td><td>{p.final_retrieval_score:.3f}</td></tr>"
            for p in packet.precedents[:5]
        )
        st.markdown(
            "<div class='sub-h'>Retrieved precedents</div>"
            "<table class='ptable'><thead><tr><th>#</th><th>Case</th><th>Asset</th>"
            f"<th>Historical outcome</th><th>Score</th></tr></thead><tbody>{rows}</tbody></table>",
            unsafe_allow_html=True,
        )


def _key_params(asset: Any) -> None:
    data = asset.model_dump(mode="json")
    wanted = [
        ("Population", "target_population"),
        ("Mechanism", "mechanism"),
        ("BMI threshold", "bmi_threshold"),
        ("Mean weight loss", "mean_weight_loss"),
        ("Comparator", "comparator"),
        ("ICER", "icer"),
        ("Annual price", "annual_price"),
    ]
    cells = ""
    for label, key in wanted:
        cells += (
            f"<div class='kp'><span class='kp-k'>{label}</span>"
            f"<span class='kp-v'>{html.escape(_fmt_asset_value(data.get(key)))}</span></div>"
        )
    name = html.escape(str(data.get("asset_name") or "Asset"))
    st.markdown(
        f"<div class='sub-h'>{name} — key parameters</div><div class='kpgrid'>{cells}</div>",
        unsafe_allow_html=True,
    )


# ---- Stage 2: Deterministic precedent -----------------------------------

def _precedent_section(pc: Any) -> None:
    if not pc.closest_precedent_case_id:
        st.markdown("<div class='warnline'>No precedent was close enough to compare against.</div>", unsafe_allow_html=True)
        return

    score = pc.similarity_score if isinstance(pc.similarity_score, (int, float)) else None
    bar = ""
    if score is not None:
        pct = max(0.0, min(1.0, score)) * 100
        bar = (
            f"<div class='simwrap'><div class='simval'>{score:.2f}</div>"
            f"<div class='simbar'><div class='simfill' style='width:{pct:.0f}%'></div></div>"
            "<div class='simcap'>retrieval similarity</div></div>"
        )
    st.markdown(
        f"""
        <div class="panel precpanel">
          <div class="prec-h">
            <div><span class="prec-case mono">{pc.closest_precedent_case_id}</span>
              <span class="prec-name">{html.escape(pc.closest_precedent_asset_name or "unnamed")}</span></div>
            {bar}
          </div>
          <p class="prec-note">Selected deterministically from retrieval scores — not produced by the LLM.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    a, b, c = st.columns(3, gap="medium")
    _list_col(a, "Similarities", pc.similarities, "green")
    _list_col(b, "Differences", pc.differences, "amber")
    _list_col(c, "Historical restrictions", pc.historical_restrictions, "blue")

    if pc.other_precedents_considered:
        st.markdown(
            "<div class='muted small'>Also considered: "
            + ", ".join(f"<span class='mono'>{x}</span>" for x in pc.other_precedents_considered)
            + "</div>",
            unsafe_allow_html=True,
        )


# ---- Stage 3: LLM reasoning -------------------------------------------

def _reasoning_section(reasoning: Any) -> None:
    pos, neg = st.columns(2, gap="medium")
    with pos:
        st.markdown("<div class='sub-h ok'>Positive drivers</div>", unsafe_allow_html=True)
        _drivers(reasoning.positive_drivers)
    with neg:
        st.markdown("<div class='sub-h bad'>Negative drivers</div>", unsafe_allow_html=True)
        _drivers(reasoning.negative_drivers)

    gap, res = st.columns(2, gap="medium")
    with gap:
        st.markdown("<div class='sub-h'>Evidence gaps</div>", unsafe_allow_html=True)
        if reasoning.evidence_gaps:
            for g in reasoning.evidence_gaps:
                _ucard(
                    _badge(_humanize(g.status), "amber") + _badge(_humanize(g.importance), "muted"),
                    g.gap,
                    g.likely_impact,
                    g.sources,
                    foot_extra=f"Action: {html.escape(g.recommended_action)}",
                )
        else:
            st.markdown("<div class='muted small'>None identified.</div>", unsafe_allow_html=True)
    with res:
        st.markdown("<div class='sub-h'>Suggested restrictions</div>", unsafe_allow_html=True)
        if reasoning.suggested_restrictions:
            for r in reasoning.suggested_restrictions:
                _ucard(
                    _badge(_humanize(r.inference_status), "blue"),
                    r.restriction,
                    f"Basis: {html.escape(r.historical_basis)}",
                    r.sources,
                )
        else:
            st.markdown("<div class='muted small'>None suggested.</div>", unsafe_allow_html=True)

    sm = reasoning.preliminary_recommendation.severity_modifier
    st.markdown(
        f"<div class='sevline'>{_badge('Severity modifier', 'muted')}{_badge(_humanize(sm.weight), 'amber')}"
        f"<span>{html.escape(sm.rationale)}</span></div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"<div class='narrative'><span class='nlabel'>Reasoning narrative</span>"
        f"<p>{html.escape(reasoning.reasoning_narrative)}</p>"
        f"<span class='nrat'>{html.escape(reasoning.preliminary_recommendation.rationale)}</span></div>",
        unsafe_allow_html=True,
    )


def _drivers(drivers: Any) -> None:
    if not drivers:
        st.markdown("<div class='muted small'>None identified.</div>", unsafe_allow_html=True)
        return
    for d in drivers:
        _ucard(
            _badge(_humanize(d.importance), "muted") + _badge(_humanize(d.evidence_status), "amber"),
            d.driver,
            d.rationale,
            d.sources,
        )


# ---- Stage 4: Verification ------------------------------------------

def _verification_section(v: Any) -> None:
    status = _enum(v.overall_status)
    label, cls, icon = _STATUS_META.get(status, (status.upper(), "muted", "?"))
    passed = sum(1 for c in v.deterministic_checks if c.passed)
    total = len(v.deterministic_checks)

    st.markdown(
        f"<div class='vhead'><span class='pill pill-{cls}'>{icon} {label}</span>"
        f"<span class='vmeta'>verifier <b>{html.escape(str(v.verifier_model_used or 'n/a'))}</b>"
        f" · reasoning <b>{html.escape(str(v.reasoning_model_used or 'n/a'))}</b>"
        f" · deterministic checks {passed}/{total}</span></div>",
        unsafe_allow_html=True,
    )

    if v.critical_issues:
        st.markdown("<div class='sub-h bad'>Critical issues</div>", unsafe_allow_html=True)
        for issue in v.critical_issues:
            st.markdown(f"<div class='critline'>✕ {html.escape(issue)}</div>", unsafe_allow_html=True)

    st.markdown("<div class='sub-h'>Deterministic checks</div>", unsafe_allow_html=True)
    rows = ""
    for c in v.deterministic_checks:
        mark = "✓" if c.passed else "✕"
        klass = "dc-ok" if c.passed else "dc-bad"
        extra = (
            "<div class='dc-x'>" + "; ".join(html.escape(x) for x in c.offending_items) + "</div>"
            if c.offending_items
            else ""
        )
        rows += (
            f"<div class='dcitem {klass}'><span class='dc-m'>{mark}</span>"
            f"<div><b>{html.escape(c.name)}</b><div class='dc-d'>{html.escape(c.detail)}</div>{extra}</div></div>"
        )
    st.markdown(f"<div class='dcgrid'>{rows}</div>", unsafe_allow_html=True)

    st.markdown("<div class='sub-h'>Claim-level verification</div>", unsafe_allow_html=True)
    only_issues = st.toggle(
        "Show only claims needing attention", value=bool(v.critical_issues), key="only_issues"
    )
    shown = 0
    for c in sorted(v.claim_checks, key=lambda x: _SUPPORT_ORDER.index(_enum(x.support_level))
                    if _enum(x.support_level) in _SUPPORT_ORDER else 99):
        level = _enum(c.support_level)
        if only_issues and level in ("verified", "partially_supported") and not c.required_revision:
            continue
        shown += 1
        lbl, kind = _SUPPORT_META.get(level, (level, "muted"))
        head = (
            _badge(lbl, kind)
            + f"<span class='ctype'>{_humanize(c.claim_type)}</span>"
            + f"<span class='corigin'>{_enum(c.origin)}</span>"
        )
        foot = _src_badges(c.checked_against or c.cited_sources, prefix="checked: ")
        rev = (
            f"<div class='revline'>Required revision — {html.escape(c.required_revision)}</div>"
            if c.required_revision
            else ""
        )
        st.markdown(
            f"<div class='ucard claim-{kind}'><div class='uc-h'>{head}</div>"
            f"<div class='uc-t'>{html.escape(c.claim)}</div>"
            f"<div class='uc-b'>{html.escape(c.reason)}</div>{rev}"
            + (f"<div class='uc-f'>{foot}</div>" if foot else "")
            + "</div>",
            unsafe_allow_html=True,
        )
    if not shown:
        st.markdown("<div class='muted small'>All claims verified — nothing needs attention.</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Raw data (judges / debugging)
# ---------------------------------------------------------------------------

def _raw_data(packet: Any, reasoning: Any, verification: Any) -> None:
    st.divider()
    with st.expander("Raw data & JSON — for judges / debugging"):
        tabs = st.tabs(["Asset profile", "All evidence", "EvidencePacket", "ReasoningOutput", "VerificationOutput"])
        with tabs[0]:
            st.dataframe(_asset_rows(packet.asset), use_container_width=True, hide_index=True)
        with tabs[1]:
            st.json([e.model_dump(mode="json") for e in packet.retrieved_evidence])
        with tabs[2]:
            st.json(packet.model_dump(mode="json"))
        with tabs[3]:
            st.json(reasoning.model_dump(mode="json"))
        with tabs[4]:
            st.json(verification.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# Small render helpers
# ---------------------------------------------------------------------------

def _enum(value: Any) -> Any:
    return getattr(value, "value", value)


def _humanize(value: Any) -> str:
    raw = str(_enum(value) or "").replace("_", " ").strip()
    return raw[:1].upper() + raw[1:] if raw else "—"


def _badge(text: Any, kind: str) -> str:
    return f"<span class='badge badge-{kind}'>{html.escape(str(text))}</span>"


def _src_badges(refs: Any, prefix: str = "") -> str:
    out = []
    for s in refs or []:
        if getattr(s, "chunk_id", None):
            out.append(f"<span class='src'>{html.escape(s.chunk_id)}</span>")
        if getattr(s, "case_id", None):
            out.append(f"<span class='src'>case {html.escape(s.case_id)}</span>")
        if getattr(s, "note", None):
            out.append(f"<span class='src src-note'>{html.escape(str(s.note))}</span>")
    if not out:
        return ""
    return f"<span class='srcp'>{prefix}</span>" + "".join(out)


def _ucard(head_html: str, title: Any, body: Any, sources: Any, foot_extra: str = "") -> None:
    foot = _src_badges(sources)
    if foot_extra:
        foot = (foot + " · " if foot else "") + f"<span class='muted'>{foot_extra}</span>"
    st.markdown(
        f"<div class='ucard'><div class='uc-h'>{head_html}</div>"
        f"<div class='uc-t'>{html.escape(str(title))}</div>"
        f"<div class='uc-b'>{html.escape(str(body))}</div>"
        + (f"<div class='uc-f'>{foot}</div>" if foot else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def _list_col(col: Any, title: str, items: Any, kind: str) -> None:
    body = (
        "".join(f"<li>{html.escape(str(x))}</li>" for x in items)
        if items
        else "<li class='muted'>—</li>"
    )
    col.markdown(
        f"<div class='listcol'><div class='lc-h badge-{kind}'>{title}</div><ul>{body}</ul></div>",
        unsafe_allow_html=True,
    )


def _stage_header(num: int, title: str, subtitle: str, chip: str, kind: str) -> None:
    st.markdown(
        f"""
        <div class="stagehead sh-{kind}">
          <span class="stagenum">{num}</span>
          <span class="stagetitle">{title}</span>
          <span class="stagechip chip-{kind}">{chip}</span>
          <span class="stagesub">{subtitle}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _connector() -> None:
    st.markdown("<div class='flowconn'>↓</div>", unsafe_allow_html=True)


def _safety_divider() -> None:
    st.markdown(
        "<div class='safetybar'><span>🛡 independent verification layer</span></div>",
        unsafe_allow_html=True,
    )


def _asset_rows(asset: Any) -> list[dict[str, str]]:
    data = asset.model_dump(mode="json")
    rows: list[dict[str, str]] = []
    for key, val in data.items():
        if key == "asset_name":
            continue
        rows.append({"Field": key.replace("_", " "), "Value": _fmt_asset_value(val)})
    return rows


def _fmt_asset_value(val: Any) -> str:
    if val is None:
        return "—"
    if not isinstance(val, dict):
        return str(val)
    status = val.get("status")
    tail = f"  ({status})" if status and status not in ("company_provided", None) else ""
    if val.get("value") is not None:
        out = str(val["value"])
        if val.get("unit"):
            out += f" {val['unit']}"
        if val.get("timepoint"):
            out += f" @ {val['timepoint']}"
        return out + tail
    if val.get("summary"):
        return f"{val['summary']}{tail}"
    if val.get("minimum") is not None or val.get("maximum") is not None:
        return f"{val.get('minimum')}–{val.get('maximum')} {val.get('currency') or ''}".strip() + tail
    return (status or "not available").replace("_", " ")


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

def _style() -> None:
    st.markdown(
        """
        <style>
        :root {
          --blue:#2f56d9; --blue-soft:#e8ecfd;
          --ok:#0f7a52; --ok-soft:#e6f5ee;
          --warn:#8a5a00; --warn-soft:#fbf0d9;
          --bad:#b3271c; --bad-soft:#fbe6e3;
          --violet:#6a3fd0; --violet-soft:#efe9fb;
          --ink:#1b2330; --muted:#5f6b7a; --line:#e3e7ee; --card:#ffffff;
        }
        .stApp { background:#f4f6f9; color:var(--ink); }
        .shell { max-width:1160px; margin:0 auto; }
        .block-container { padding-top:2.2rem; }
        h1,h2,h3,h4 { color:var(--ink); }
        .muted { color:var(--muted); }
        .small { font-size:.82rem; }
        .mono { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }

        .hero { padding:.2rem 0 1rem; }
        .eyebrow { margin:0; color:var(--blue); font-weight:800; letter-spacing:.09em; font-size:.72rem; text-transform:uppercase; }
        .hero h1 { font-size:2.3rem; margin:.15rem 0 .2rem; letter-spacing:-.01em; }
        .hero .sub { margin:0; color:var(--muted); font-size:1rem; }

        .pipeline { display:flex; align-items:center; gap:0; overflow-x:auto; padding:.9rem 0 .2rem; margin:.4rem 0 1.1rem; border-top:1px solid var(--line); border-bottom:1px solid var(--line); }
        .pnode { display:flex; align-items:center; gap:.45rem; white-space:nowrap; padding:0 .2rem; }
        .pn-dot { width:1.55rem; height:1.55rem; border-radius:50%; display:inline-flex; align-items:center; justify-content:center; font-size:.8rem; font-weight:800; background:#e4e7ee; color:var(--muted); }
        .pn-name { font-size:.82rem; font-weight:600; color:var(--muted); }
        .pnode.done .pn-dot { background:var(--blue); color:#fff; }
        .pnode.done .pn-name { color:var(--ink); }
        .pconn { flex:1 0 26px; height:2px; background:#d6dbe4; margin:0 .55rem; }
        .pconn.done { background:var(--blue); }

        .panel { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:1rem 1.15rem; }
        .landing ol { margin:.3rem 0 .5rem 1.1rem; padding:0; }
        .landing li { margin:.28rem 0; }

        /* verdict hero */
        .verdict { display:flex; align-items:center; gap:1rem; border-radius:14px; padding:1rem 1.2rem; margin:.2rem 0 .7rem; border:1px solid var(--line); flex-wrap:wrap; }
        .verdict-ok { background:var(--ok-soft); border-color:#bfe3d2; }
        .verdict-warn { background:var(--warn-soft); border-color:#ecd6a6; }
        .verdict-bad { background:var(--bad-soft); border-color:#efc4bf; }
        .verdict-flag { display:flex; align-items:center; gap:.55rem; }
        .vf-icon { font-size:1.15rem; }
        .vf-label { font-size:1.45rem; font-weight:900; letter-spacing:.03em; }
        .verdict-ok .verdict-flag { color:var(--ok); }
        .verdict-warn .verdict-flag { color:var(--warn); }
        .verdict-bad .verdict-flag { color:var(--bad); }
        .verdict-summary { color:var(--ink); font-size:.92rem; flex:1; min-width:240px; }

        .vgrid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:.8rem; margin:.2rem 0 .3rem; }
        .vcard { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:.8rem .95rem; display:flex; flex-direction:column; gap:.3rem; }
        .vcard.accent-bad { border-color:#efc4bf; background:var(--bad-soft); }
        .vcard.accent-ok { border-color:var(--line); }
        .vk { font-size:.7rem; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); font-weight:800; }
        .vv { font-size:1.3rem; font-weight:800; line-height:1.15; }
        .vv-mini { display:flex; flex-wrap:wrap; gap:.3rem; }
        .vs { font-size:.8rem; color:var(--muted); }
        .disclaimer { font-size:.76rem; color:var(--muted); font-style:italic; margin:.1rem 0 .2rem; }

        /* stage headers */
        .stagehead { display:flex; align-items:center; gap:.6rem; flex-wrap:wrap; margin:1.7rem 0 .8rem; padding:.5rem 0 .55rem; border-bottom:2px solid var(--line); }
        .stagenum { width:1.7rem; height:1.7rem; border-radius:7px; background:var(--blue); color:#fff; font-weight:800; display:inline-flex; align-items:center; justify-content:center; font-size:.95rem; }
        .sh-amber .stagenum { background:var(--warn); }
        .sh-violet .stagenum { background:var(--violet); }
        .stagetitle { font-size:1.22rem; font-weight:800; }
        .stagesub { font-size:.83rem; color:var(--muted); flex-basis:100%; }
        .stagechip { font-size:.66rem; font-weight:800; text-transform:uppercase; letter-spacing:.06em; padding:.12rem .5rem; border-radius:999px; }
        .chip-blue { background:var(--blue-soft); color:var(--blue); }
        .chip-amber { background:var(--warn-soft); color:var(--warn); }
        .chip-violet { background:var(--violet-soft); color:var(--violet); }

        .flowconn { text-align:center; color:#b7c0cd; font-size:1.15rem; line-height:1; margin:.5rem 0 -.2rem; }
        .safetybar { margin:2rem 0 0; text-align:center; }
        .safetybar span { display:inline-block; background:var(--violet-soft); color:var(--violet); font-weight:800; font-size:.74rem; letter-spacing:.08em; text-transform:uppercase; padding:.28rem .8rem; border-radius:999px; border:1px solid #ddd2f5; }

        .sub-h { font-weight:800; font-size:.82rem; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); margin:1rem 0 .5rem; }
        .sub-h.ok { color:var(--ok); } .sub-h.bad { color:var(--bad); }

        /* key params */
        .kpgrid { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:.5rem; }
        .kp { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:.5rem .7rem; display:flex; flex-direction:column; gap:.15rem; }
        .kp-k { font-size:.68rem; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); font-weight:800; }
        .kp-v { font-size:.9rem; font-weight:600; }

        .chiprow { display:flex; flex-wrap:wrap; gap:.5rem; margin:.9rem 0 .2rem; }
        .statchip { background:var(--card); border:1px solid var(--line); border-radius:999px; padding:.28rem .75rem; font-size:.8rem; color:var(--muted); }
        .statchip b { color:var(--ink); margin-right:.25rem; }

        .warnline { background:var(--warn-soft); border-left:3px solid var(--warn); border-radius:6px; padding:.4rem .65rem; margin:.3rem 0; font-size:.85rem; }
        .critline { background:var(--bad-soft); border-left:3px solid var(--bad); border-radius:6px; padding:.45rem .7rem; margin:.3rem 0; font-size:.86rem; font-weight:600; }

        /* evidence cards */
        .ecard { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:.6rem .8rem; margin:.4rem 0; }
        .ecard-h { display:flex; flex-wrap:wrap; gap:.3rem; margin-bottom:.35rem; }
        .ecard-b { font-size:.9rem; line-height:1.5; }
        .ecard-f { margin-top:.4rem; display:flex; gap:.3rem; flex-wrap:wrap; }
        .drv { background:#eef1f6; color:#465268; border-radius:4px; padding:.02rem .4rem; font-size:.7rem; font-weight:600; }

        .ptable { width:100%; border-collapse:collapse; font-size:.84rem; margin-top:.3rem; }
        .ptable th { text-align:left; color:var(--muted); font-size:.7rem; text-transform:uppercase; letter-spacing:.04em; padding:.35rem .5rem; border-bottom:1px solid var(--line); }
        .ptable td { padding:.4rem .5rem; border-bottom:1px solid #eef1f5; }

        /* precedent panel */
        .precpanel { border-left:4px solid var(--blue); }
        .prec-h { display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap; }
        .prec-case { font-size:1.05rem; font-weight:800; color:var(--blue); }
        .prec-name { font-size:1.05rem; font-weight:700; margin-left:.4rem; }
        .prec-note { margin:.5rem 0 0; font-size:.78rem; color:var(--muted); }
        .simwrap { text-align:right; min-width:150px; }
        .simval { font-size:1.5rem; font-weight:900; line-height:1; }
        .simbar { height:6px; background:#e4e7ee; border-radius:4px; margin:.3rem 0 .15rem; overflow:hidden; }
        .simfill { height:100%; background:var(--blue); }
        .simcap { font-size:.68rem; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }

        .listcol { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:.55rem .8rem; height:100%; }
        .lc-h { display:inline-block; font-size:.68rem; font-weight:800; text-transform:uppercase; letter-spacing:.05em; padding:.1rem .45rem; border-radius:5px; margin-bottom:.35rem; }
        .listcol ul { margin:0; padding-left:1.05rem; }
        .listcol li { font-size:.85rem; margin:.2rem 0; }

        /* generic unit card (drivers, gaps, restrictions, claims) */
        .ucard { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:.6rem .8rem; margin:.4rem 0; border-left:3px solid var(--line); }
        .uc-h { display:flex; flex-wrap:wrap; gap:.3rem; align-items:center; margin-bottom:.3rem; }
        .uc-t { font-weight:700; font-size:.92rem; }
        .uc-b { font-size:.86rem; color:#33404f; line-height:1.5; margin-top:.15rem; }
        .uc-f { margin-top:.4rem; display:flex; flex-wrap:wrap; gap:.3rem; align-items:center; }
        .claim-green { border-left-color:var(--ok); }
        .claim-amber { border-left-color:var(--warn); }
        .claim-red { border-left-color:var(--bad); }
        .claim-muted { border-left-color:#9aa4b2; }
        .revline { margin-top:.4rem; background:var(--warn-soft); border-left:3px solid var(--warn); border-radius:5px; padding:.35rem .6rem; font-size:.82rem; }
        .ctype { font-weight:700; font-size:.8rem; color:#3a4655; }
        .corigin { font-size:.72rem; color:#94a0af; }

        .sevline { display:flex; align-items:center; gap:.4rem; flex-wrap:wrap; font-size:.85rem; margin:.8rem 0 .2rem; }
        .narrative { background:var(--card); border:1px solid var(--line); border-left:4px solid var(--warn); border-radius:10px; padding:.7rem .95rem; margin:.7rem 0 .2rem; }
        .narrative .nlabel { font-size:.66rem; font-weight:800; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); }
        .narrative p { margin:.3rem 0 .35rem; font-size:.92rem; line-height:1.55; }
        .narrative .nrat { font-size:.8rem; color:var(--muted); }

        .vhead { display:flex; align-items:center; gap:.7rem; flex-wrap:wrap; margin:.2rem 0 .3rem; }
        .vmeta { font-size:.76rem; color:var(--muted); }
        .pill { display:inline-block; border-radius:999px; padding:.18rem .7rem; font-size:.82rem; font-weight:800; letter-spacing:.02em; }
        .pill-ok { background:var(--ok-soft); color:var(--ok); }
        .pill-warn { background:var(--warn-soft); color:var(--warn); }
        .pill-bad { background:var(--bad-soft); color:var(--bad); }
        .pill-muted { background:#eceef2; color:var(--muted); }

        .dcgrid { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:.5rem; }
        .dcitem { display:flex; gap:.55rem; background:var(--card); border:1px solid var(--line); border-radius:9px; padding:.5rem .7rem; font-size:.83rem; }
        .dc-m { font-weight:900; }
        .dc-ok .dc-m { color:var(--ok); }
        .dc-bad { border-color:#efc4bf; background:var(--bad-soft); }
        .dc-bad .dc-m { color:var(--bad); }
        .dc-d { color:var(--muted); font-size:.78rem; margin-top:.1rem; }
        .dc-x { color:var(--bad); font-size:.76rem; margin-top:.2rem; }

        /* badges + source chips */
        .badge { display:inline-block; border-radius:5px; padding:.05rem .42rem; font-size:.7rem; font-weight:700; }
        .badge-blue { background:var(--blue-soft); color:var(--blue); }
        .badge-green { background:var(--ok-soft); color:var(--ok); }
        .badge-amber { background:var(--warn-soft); color:var(--warn); }
        .badge-red { background:var(--bad-soft); color:var(--bad); }
        .badge-muted { background:#eceef2; color:#4c5563; }
        .badge-mono { background:#eef1f6; color:#3f4a5c; font-family:ui-monospace,Menlo,monospace; }
        .mini { display:inline-block; border-radius:5px; padding:.08rem .45rem; font-size:.72rem; font-weight:700; }
        .src { background:#f1f3f7; border:1px solid #e2e6ec; color:#45506a; border-radius:4px; padding:.02rem .38rem; font-size:.7rem; font-family:ui-monospace,Menlo,monospace; }
        .src-note { font-family:inherit; }
        .srcp { font-size:.72rem; color:var(--muted); margin-right:.15rem; }

        [data-testid="stExpander"] { border:1px solid var(--line); border-radius:10px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
