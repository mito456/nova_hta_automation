"""Streamlit UI for the HTA Outcome Predictor — progressive-disclosure presentation.

Presentation only. It reads the objects returned by
``pipeline.ui_adapter.run_uploaded_analysis`` and never touches WS2/WS3/WS4
logic, schemas or pipeline contracts.

Layout: a busy user gets the answer on **Overview**; an HTA expert drills into
**Assessment / Actions & Insights / Precedents / Evidence** without ever
re-running the pipeline (the result is held in ``st.session_state``).

Historical precedent facts shown on the Precedents / Assessment views come from
``pipeline.precedent_metadata`` — a strictly read-only adapter that runs *after*
the pipeline completes and only for precedents retrieval actually returned. That
material is labelled "historical precedent metadata", never presented as new
reasoning.
"""

from __future__ import annotations

import html
from typing import Any, Callable

import streamlit as st

from pipeline.ui_adapter import run_uploaded_analysis, save_upload
from pipeline import ui_view as view
from pipeline.precedent_metadata import COMPARISON_FIELDS, load_precedent_metadata, restriction_label

st.set_page_config(page_title="HTA Outcome Predictor", page_icon="🔬", layout="wide")

# overall verification status -> (label, css suffix, icon)
# NB: WS4 performs automated evidence-integrity and consistency checks, not
# independent clinical/factual validation — the labels reflect that (FIX 4.6).
_STATUS_META = {
    "verified": ("CHECKS PASSED", "ok", "✓"),
    "needs_revision": ("NEEDS REVISION", "warn", "▲"),
    "failed": ("CHECKS FAILED", "bad", "✕"),
}
# per-claim support level -> (short label, badge kind)
_SUPPORT_META = {
    "verified": ("Supported by evidence", "green"),
    "partially_supported": ("Partial", "amber"),
    "unsupported": ("Unsupported", "red"),
    "contradicted": ("Contradicted", "red"),
    "unverifiable": ("Unverifiable", "muted"),
}
_SUPPORT_ORDER = ["contradicted", "unsupported", "unverifiable", "partially_supported", "verified"]

_READINESS_KIND = {
    "Strong": "green",
    "Moderate": "blue",
    "Weak": "amber",
    "Evidence gap": "amber",
    "Conflicting": "red",
    "Uncertain": "muted",
}

# thin aliases so the render helpers read cleanly
_enum = view.enum_value
_humanize = view.humanize


# ---------------------------------------------------------------------------
# Entry point / routing
# ---------------------------------------------------------------------------

def main() -> None:
    _style()
    st.session_state.setdefault("nav", "Overview")
    st.session_state.setdefault("compare_case", None)
    result = st.session_state.get("analysis")
    _sidebar(result)

    st.markdown("<div class='shell'>", unsafe_allow_html=True)
    if result is None:
        _run_panel()
    else:
        _results_router(result)
    st.markdown("</div>", unsafe_allow_html=True)


# --- navigation callbacks (run before the rerun, so writing widget-keyed
#     session_state such as ``nav`` is allowed here but never in the script body) ---

def _nav_to(section: str) -> None:
    st.session_state["nav"] = section


def _compare_cb(case_id: str | None) -> None:
    st.session_state["compare_case"] = case_id
    st.session_state["nav"] = "Precedents"


def _related_evidence_cb(keywords: str) -> None:
    st.session_state["nav"] = "Evidence"
    st.session_state["ev_query"] = keywords
    for key in ("ev_case", "ev_role", "ev_type", "ev_tag"):
        st.session_state[key] = []


def _clear_filters_cb() -> None:
    for key in ("ev_case", "ev_role", "ev_type", "ev_tag"):
        st.session_state[key] = []
    st.session_state["ev_query"] = ""


def _gaps_cb() -> None:
    st.session_state["nav"] = "Assessment"
    st.session_state["assess_tab"] = "Evidence gaps"


def _new_analysis_cb() -> None:
    for key in (
        "analysis", "analysis_meta", "prec_meta", "compare_case", "assess_tab",
        "ev_case", "ev_role", "ev_type", "ev_tag", "ev_query", "show_ids",
    ):
        st.session_state.pop(key, None)
    st.session_state["nav"] = "Overview"


def _results_router(result: Any) -> None:
    pages: dict[str, Callable[[Any], None]] = {
        "Overview": render_overview,
        "Assessment": render_assessment,
        "Actions": render_actions,
        "Precedents": render_precedents,
        "Evidence": render_evidence,
        "Methodology": render_methodology,
    }
    nav = st.session_state.get("nav", "Overview")
    pages.get(nav, render_overview)(result)


# ---------------------------------------------------------------------------
# Chrome: sidebar, header, run panel
# ---------------------------------------------------------------------------

def _sidebar(result: Any) -> None:
    with st.sidebar:
        st.markdown(
            "<div class='brand'>HTA</div><div class='brand-sub'>Outcome Predictor</div>",
            unsafe_allow_html=True,
        )
        if result is None:
            st.markdown(
                "<p class='sb-hint'>Upload a company submission and run the "
                "analysis to begin.</p>",
                unsafe_allow_html=True,
            )
            return

        st.markdown("<div class='sb-rule'></div>", unsafe_allow_html=True)
        st.radio(
            "Section",
            view.NAV_SECTIONS,
            key="nav",
            label_visibility="collapsed",
            format_func=lambda s: view.NAV_LABELS.get(s, s),
        )
        st.markdown("<div class='sb-rule'></div>", unsafe_allow_html=True)
        st.button(
            "＋  New analysis",
            use_container_width=True,
            on_click=_new_analysis_cb,
            key="sb-new",
        )


def _header() -> None:
    st.markdown(
        """
        <header class="hero">
          <p class="eyebrow">NICE-style Health Technology Assessment</p>
          <h1>HTA Outcome Predictor</h1>
          <p class="sub">Retrieval-grounded appraisal reasoning with an automated verification-checks layer.</p>
        </header>
        """,
        unsafe_allow_html=True,
    )


def _run_panel() -> None:
    _header()

    upload = st.file_uploader(
        "Company submission — PDF, DOCX, or a structured JSON asset profile",
        type=["pdf", "docx", "json"],
    )

    ctrl_l, ctrl_r = st.columns([3, 2], gap="large", vertical_alignment="center")
    with ctrl_l:
        mock = st.toggle(
            "Offline mode — deterministic mock, no API calls", value=True, key="mock_mode"
        )
    with ctrl_r:
        run = st.button(
            "Run analysis", type="primary", use_container_width=True, disabled=upload is None
        )

    if upload is not None:
        ext = (upload.name.rsplit(".", 1)[-1] or "?").upper()
        st.caption(f"📄 {upload.name} · {ext} · {upload.size / 1024:,.1f} KB")

    if upload is None:
        _landing()
        return

    if not run:
        return

    # PART 12 — isolate every run. Bind a fresh id + the selected mode and drop
    # any previously displayed result *before* running, so a failure can never
    # leave the previous (possibly other-mode) analysis on screen and two runs
    # are never merged.
    import uuid

    run_mode = "offline" if mock else "live"
    analysis_id = uuid.uuid4().hex
    for key in (
        "analysis", "prec_meta", "compare_case", "assess_tab",
        "ev_case", "ev_role", "ev_type", "ev_tag", "ev_query", "show_ids",
    ):
        st.session_state.pop(key, None)
    st.session_state["analysis_meta"] = {"id": analysis_id, "mode": run_mode, "status": "running"}

    status = st.status("Starting analysis…", expanded=True)
    try:
        saved_path = save_upload(upload.name, upload.getvalue())

        def on_stage(stage: str) -> None:
            status.update(label=stage, state="running", expanded=True)

        result = run_uploaded_analysis(saved_path, use_mock_reasoning=mock, on_stage=on_stage)
    except Exception as exc:  # noqa: BLE001 - surface failures to the demo operator
        status.update(label="Analysis failed", state="error", expanded=True)
        st.session_state["analysis_meta"] = {"id": analysis_id, "mode": run_mode, "status": "failed"}
        st.error(f"{type(exc).__name__}: {exc}")
        st.caption(
            "Check the upload contract, the LanceDB index, and — outside offline mode — the API key."
        )
        return

    status.update(label="Analysis complete", state="complete", expanded=False)

    # Read-only historical enrichment — after a successful run, only for the
    # precedents the pipeline returned. Never blocks the results UI.
    try:
        case_ids = [p.case_id for p in result.evidence_packet.precedents]
        st.session_state["prec_meta"] = load_precedent_metadata(case_ids)
    except Exception:  # noqa: BLE001 - enrichment is optional
        st.session_state["prec_meta"] = {}

    st.session_state["analysis"] = result
    st.session_state["analysis_meta"] = {
        "id": analysis_id,
        "mode": run_mode,
        "status": "complete",
        "provenance": getattr(result, "provenance", {}),
    }
    st.session_state["nav"] = "Overview"
    st.session_state["compare_case"] = None
    for key in ("assess_tab", "ev_case", "ev_role", "ev_type", "ev_tag", "ev_query", "show_ids"):
        st.session_state.pop(key, None)
    st.rerun()


def _landing() -> None:
    st.markdown(
        """
        <div class="panel landing">
          <h3>What this does</h3>
          <ol>
            <li><b>Evidence</b> — retrieves comparable NICE precedents and passages from the knowledge base.</li>
            <li><b>Deterministic precedent</b> — picks the closest precedent in code (authoritative).</li>
            <li><b>LLM reasoning</b> — a preliminary, independent read: drivers, gaps, restrictions, a recommendation.</li>
            <li><b>Verification checks</b> — automated evidence-integrity and consistency checks: every claim is traced to the evidence packet, numbers to their source, and the output is checked for duplication, generic actions and unsupported restrictions. Not independent clinical validation.</li>
          </ol>
          <p class="muted">Start with <code>examples/asset_input.json</code>. Offline mode runs the whole chain with no API key.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 1. OVERVIEW
# ---------------------------------------------------------------------------

def render_overview(result: Any) -> None:
    packet = result.evidence_packet
    reasoning = result.reasoning_output
    verification = result.verification_output
    asset = packet.asset
    rec = reasoning.preliminary_recommendation
    prec_meta = st.session_state.get("prec_meta", {})

    _page_head("Assessment Overview", "The likely HTA outcome at a glance")

    # ---- 2. project context (inline, not a card) ----
    phase = view.asset_field(asset, "development_phase")
    pop = view.asset_field(asset, "target_population")
    ctx_bits = " · ".join(x for x in (pop, phase) if x and x != "—")
    st.markdown(
        f"""
        <div class="projctx">
          <div class="projctx-name">{html.escape(str(asset.asset_name or 'Asset'))}</div>
          <div class="projctx-sub">{html.escape(ctx_bits)}</div>
          <div class="projctx-domain">
            <span class="k">Assessment domain</span>
            <span class="v">Obesity / weight management</span>
            <span class="hint">fixed application scope</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for note in result.warnings:
        st.markdown(f"<p class='softnote'>{html.escape(note)}</p>", unsafe_allow_html=True)

    _rule()

    # ---- 3. main outcome — the single hero container ----
    ov = view.outcome_display(rec.category)
    conf = view.confidence_display(rec.confidence)
    st.markdown(
        f"""
        <div class="outcome outcome-{ov.tone}">
          <div class="outcome-label">Assessment outcome</div>
          <div class="outcome-headline">
            <span class="outcome-icon">{ov.icon}</span>{html.escape(ov.headline)}
          </div>
          <p class="outcome-blurb">{html.escape(ov.blurb)}</p>
          <div class="outcome-foot">
            <span class="of-k">Confidence</span>
            <span class="of-v">{html.escape(conf)}</span>
            <span class="of-dot"></span>
            <span class="of-k">Classification</span>
            <span class="of-v of-dim">{html.escape(ov.classification)}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _rule()

    # ---- 4. why this outcome ----
    st.markdown("<h3 class='sec'>Why this outcome?</h3>", unsafe_allow_html=True)
    pos_why = view.why_positive(reasoning, 3)
    unc_why = view.why_uncertainty(reasoning, 3)
    pos_items = "".join(f"<li>{html.escape(x)}</li>" for x in pos_why) or "<li class='muted'>None identified</li>"
    unc_items = "".join(f"<li>{html.escape(x)}</li>" for x in unc_why) or "<li class='muted'>None identified</li>"
    st.markdown(
        f"""
        <div class="whygrid">
          <div class="whycol">
            <div class="why-h">Positive evidence was identified for</div>
            <ul>{pos_items}</ul>
          </div>
          <div class="whycol">
            <div class="why-h why-h-warn">Important uncertainties remain around</div>
            <ul>{unc_items}</ul>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pc = reasoning.precedent_comparison
    if pc.closest_precedent_case_id:
        hist = prec_meta.get(pc.closest_precedent_case_id)
        name = pc.closest_precedent_asset_name or pc.closest_precedent_case_id
        extra = ""
        if hist and hist.recommendation_class:
            extra = f" · historical NICE outcome: <b>{_humanize(hist.recommendation_class)}</b>"
        st.markdown(
            f"<p class='precline'>Closest historical precedent — "
            f"<b>{html.escape(name)}</b>{extra}</p>",
            unsafe_allow_html=True,
        )

    _rule()

    # ---- 5. strengths and concerns ----
    st.markdown("<h3 class='sec'>Strengths and concerns</h3>", unsafe_allow_html=True)
    s_col, c_col = st.columns(2, gap="large")
    with s_col:
        _sc_list("Strengths", view.top_drivers(reasoning.positive_drivers, 3), "pos")
    with c_col:
        _sc_list("Key concerns", view.top_drivers(reasoning.negative_drivers, 3), "neg")

    # ---- 6. biggest evidence gap — distinct card ----
    gap = view.biggest_gap(reasoning.evidence_gaps)
    if gap is not None:
        _rule()
        st.markdown(
            f"""
            <div class="gapcard">
              <div class="gapcard-label">Biggest evidence gap</div>
              <div class="gapcard-title">{html.escape(view.tidy_phrase(gap.gap))}</div>
              <p class="gapcard-body">{html.escape(gap.likely_impact)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("View all evidence gaps  →", key="ov-gaps", on_click=_gaps_cb)

    # ---- 7. next best action ----
    action = view.primary_action(reasoning)
    if action:
        _rule()
        st.markdown(
            f"<h3 class='sec'>Next best action</h3>"
            f"<div class='nextaction'>{html.escape(view.tidy_phrase(action))}</div>",
            unsafe_allow_html=True,
        )

    b1, b2, _spacer = st.columns([1, 1, 2])
    with b1:
        st.button(
            "Explore full assessment  →", type="primary", key="ov-explore",
            on_click=_nav_to, args=("Assessment",),
        )
    with b2:
        if packet.retrieved_evidence:
            st.button("View evidence", key="ov-evidence", on_click=_nav_to, args=("Evidence",))
        else:
            st.markdown(
                "<p class='muted small'>No directly linked evidence is available "
                "for this assessment.</p>",
                unsafe_allow_html=True,
            )

    # ---- quiet footer: verification + mode + prototype note ----
    _rule()
    vstatus = str(_enum(verification.overall_status))
    vlabel = _STATUS_META.get(vstatus, (vstatus.upper(), "muted", "•"))[0].title()
    checks = sum(verification.support_level_counts.values())
    st.markdown(
        f"<p class='footmeta'>Automated verification checks: <b>{html.escape(vlabel)}</b> · "
        f"{len(verification.critical_issues)} critical issue(s) · {checks} claim checks"
        f"<span class='footmeta-sep'>|</span>"
        f"Analysis mode: {html.escape(view.analysis_mode_label(reasoning))}</p>"
        f"<p class='footnote'>{html.escape(view.PROTOTYPE_NOTE)}</p>",
        unsafe_allow_html=True,
    )


def _sc_list(title: str, drivers: list[Any], kind: str) -> None:
    """Compact strengths / concerns rows — no cards, subtle indicator + impact."""
    st.markdown(f"<div class='sc-h'>{html.escape(title)}</div>", unsafe_allow_html=True)
    if not drivers:
        st.markdown("<p class='muted small'>None identified.</p>", unsafe_allow_html=True)
        return
    rows = "".join(
        f"<div class='sc-row sc-{kind}'>"
        f"<div class='sc-title'>{html.escape(view.tidy_phrase(d.driver))}</div>"
        f"<div class='sc-impact'>{html.escape(view.impact_label(d.importance))}</div>"
        f"</div>"
        for d in drivers
    )
    st.markdown(f"<div class='sc-wrap'>{rows}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 2. ASSESSMENT
# ---------------------------------------------------------------------------

_ASSESS_TABS = (
    "Readiness",
    "Drivers",
    "Evidence gaps",
    "Safety",
    "Economic",
    "Restrictions",
    "Precedent detail",
)


def render_assessment(result: Any) -> None:
    reasoning = result.reasoning_output
    packet = result.evidence_packet

    _section_title("Detailed Assessment", "The full HTA analysis — progressive detail by area")
    tab = st.radio(
        "Assessment area", _ASSESS_TABS, horizontal=True, label_visibility="collapsed", key="assess_tab"
    )

    if tab == "Readiness":
        _assess_readiness(reasoning)
    elif tab == "Drivers":
        _assess_drivers(reasoning, packet)
    elif tab == "Evidence gaps":
        _assess_gaps(reasoning)
    elif tab == "Safety":
        _assess_safety(reasoning, packet)
    elif tab == "Economic":
        _assess_economic(reasoning, packet)
    elif tab == "Restrictions":
        _assess_restrictions(result)
    else:
        _assess_precedent_detail(reasoning)


def _assess_readiness(reasoning: Any) -> None:
    st.markdown(
        "<p class='muted small'>Qualitative labels derived from the reasoning output — "
        "no numeric scores are invented.</p>",
        unsafe_allow_html=True,
    )
    dims = view.readiness_labels(reasoning)
    for d in dims:
        kind = _READINESS_KIND.get(d.level, "muted")
        st.markdown(
            f"<div class='readiness-row'><span class='rn'>{html.escape(d.name)}</span>"
            f"<span class='rlvl badge-{kind}'>{html.escape(d.level)}</span></div>",
            unsafe_allow_html=True,
        )
        if d.basis:
            with st.expander(f"What informed “{d.name}”"):
                for b in d.basis:
                    st.markdown(f"- {html.escape(b)}")
    with st.expander("How these labels are derived"):
        st.text(view.READINESS_RULE_TEXT)


def _assess_drivers(reasoning: Any, packet: Any) -> None:
    st.markdown("<div class='sub-h ok'>Positive drivers</div>", unsafe_allow_html=True)
    _driver_blocks(reasoning.positive_drivers, packet, "ok")
    st.markdown("<div class='sub-h bad'>Negative drivers</div>", unsafe_allow_html=True)
    _driver_blocks(reasoning.negative_drivers, packet, "bad")


def _driver_blocks(drivers: list[Any], packet: Any, kind: str) -> None:
    if not drivers:
        st.markdown("<div class='muted small'>None identified.</div>", unsafe_allow_html=True)
        return
    for i, d in enumerate(drivers):
        head = (
            f"{_badge(_humanize(d.importance), 'muted')} "
            f"{_badge('Impact ' + _humanize(d.importance), 'green' if kind == 'ok' else 'red')} "
            f"{_badge('Evidence: ' + _humanize(d.evidence_status), 'amber')}"
        )
        st.markdown(
            f"<div class='ucard'><div class='uc-h'>{head}</div><div class='uc-t'>{html.escape(d.driver)}</div></div>",
            unsafe_allow_html=True,
        )
        with st.expander("View details"):
            st.markdown(f"**Why this matters** — {html.escape(d.rationale)}")
            _render_sources(d.sources)
            related = view.evidence_for_tags(packet, _source_tags(d.sources) or _keywords_from(d.driver))
            if related:
                st.markdown("**Supporting evidence**")
                for item in related[:3]:
                    _evidence_snippet(item)


def _assess_gaps(reasoning: Any) -> None:
    groups = {"conflicting": [], "missing": [], "weak": []}
    for g in view.sorted_gaps(reasoning.evidence_gaps):
        groups.setdefault(str(_enum(g.status)), []).append(g)

    labels = {
        "conflicting": ("Conflicting evidence", "red"),
        "missing": ("Missing evidence", "amber"),
        "weak": ("Weak evidence", "muted"),
    }
    any_shown = False
    for status, (title, kind) in labels.items():
        items = groups.get(status) or []
        if not items:
            continue
        any_shown = True
        st.markdown(f"<div class='sub-h'>{title}</div>", unsafe_allow_html=True)
        for g in items:
            _gap_card(g, kind)

    inf = view.inference_drivers(reasoning)
    if inf:
        any_shown = True
        st.markdown(
            "<div class='sub-h'>Inference-based / assumed</div>"
            "<p class='muted small'>Drivers whose evidence status marks them as inference, not established evidence.</p>",
            unsafe_allow_html=True,
        )
        for d in inf:
            st.markdown(
                f"<div class='ucard'><div class='uc-h'>{_badge(_humanize(d.evidence_status), 'amber')}"
                f"{_badge(_humanize(d.importance), 'muted')}</div>"
                f"<div class='uc-t'>{html.escape(d.driver)}</div>"
                f"<div class='uc-b'>{html.escape(d.rationale)}</div></div>",
                unsafe_allow_html=True,
            )

    if not any_shown:
        st.markdown("<div class='muted small'>No evidence gaps were identified.</div>", unsafe_allow_html=True)


def _gap_card(g: Any, kind: str) -> None:
    head = f"{_badge(_humanize(g.status), kind)} {_badge('Importance ' + _humanize(g.importance), 'muted')}"
    st.markdown(
        f"<div class='ucard'><div class='uc-h'>{head}</div><div class='uc-t'>{html.escape(g.gap)}</div></div>",
        unsafe_allow_html=True,
    )
    with st.expander("Why it matters · what to do"):
        st.markdown(f"**Likely impact on the outcome** — {html.escape(g.likely_impact)}")
        st.markdown(f"**Recommended action** — {html.escape(g.recommended_action)}")
        _render_sources(g.sources)


def _assess_safety(reasoning: Any, packet: Any) -> None:
    asset = packet.asset
    summary = view.asset_field(asset, "safety_profile")
    st.markdown(
        f"<div class='sub-h'>Reported safety profile</div><div class='ecard'>{html.escape(summary)}</div>",
        unsafe_allow_html=True,
    )
    pos, neg = view.safety_drivers(reasoning)
    gaps = view.safety_gaps(reasoning)
    if pos:
        st.markdown("<div class='sub-h ok'>Positive observations</div>", unsafe_allow_html=True)
        _driver_blocks(pos, packet, "ok")
    if neg:
        st.markdown("<div class='sub-h bad'>Key concerns</div>", unsafe_allow_html=True)
        _driver_blocks(neg, packet, "bad")
    if gaps:
        st.markdown("<div class='sub-h'>Uncertainties</div>", unsafe_allow_html=True)
        for g in gaps:
            _gap_card(g, "amber")

    passages = view.evidence_for_tags(packet, ["safety_profile"])
    if passages:
        st.markdown("<div class='sub-h'>Retrieved safety evidence</div>", unsafe_allow_html=True)
        for item in passages:
            _evidence_snippet(item)

    if not (pos or neg or gaps or passages):
        st.markdown(
            "<div class='muted small'>The reasoning step produced no dedicated safety findings for this "
            "asset beyond the reported profile above.</div>",
            unsafe_allow_html=True,
        )


def _assess_economic(reasoning: Any, packet: Any) -> None:
    asset = packet.asset
    rows = [
        ("ICER", view.asset_field(asset, "icer")),
        ("Annual price", view.asset_field(asset, "annual_price")),
        ("Weight-regain assumption", view.asset_field(asset, "weight_regain_assumption")),
        ("Treatment duration", view.asset_field(asset, "treatment_duration")),
    ]
    cells = "".join(
        f"<div class='kp'><span class='kp-k'>{html.escape(k)}</span><span class='kp-v'>{html.escape(v)}</span></div>"
        for k, v in rows
    )
    st.markdown(f"<div class='sub-h'>Economic inputs (as provided)</div><div class='kpgrid'>{cells}</div>", unsafe_allow_html=True)

    for w in packet.retrieval_warnings:
        if "ICER" in (w.message or "") or "icer" in str(w.category or "").lower():
            st.markdown(
                f"<div class='warnline'>⚠ <b>{_humanize(w.category)}</b> — {html.escape(w.message)}</div>",
                unsafe_allow_html=True,
            )

    pos, neg = view.economic_drivers(reasoning)
    gaps = view.economic_gaps(reasoning)
    if pos:
        st.markdown("<div class='sub-h ok'>Supportive economic factors</div>", unsafe_allow_html=True)
        _driver_blocks(pos, packet, "ok")
    if neg:
        st.markdown("<div class='sub-h bad'>Economic concerns</div>", unsafe_allow_html=True)
        _driver_blocks(neg, packet, "bad")
    if gaps:
        st.markdown("<div class='sub-h'>Economic uncertainties</div>", unsafe_allow_html=True)
        for g in gaps:
            _gap_card(g, "amber")
    if not (pos or neg or gaps):
        st.markdown(
            "<div class='muted small'>No structured cost-effectiveness model is available; the reasoning step "
            "produced no dedicated economic findings.</div>",
            unsafe_allow_html=True,
        )


def _assess_restrictions(result: Any) -> None:
    reasoning = result.reasoning_output
    pc = reasoning.precedent_comparison
    prec_meta = st.session_state.get("prec_meta", {})

    st.markdown("<div class='sub-h'>Suggested restrictions — pipeline reasoning</div>", unsafe_allow_html=True)
    if reasoning.suggested_restrictions:
        for r in reasoning.suggested_restrictions:
            st.markdown(
                f"<div class='ucard'><div class='uc-h'>{_badge(_humanize(r.inference_status), 'blue')}</div>"
                f"<div class='uc-t'>{html.escape(r.restriction)}</div>"
                f"<div class='uc-b'>Basis: {html.escape(r.historical_basis)}</div></div>",
                unsafe_allow_html=True,
            )
            _render_sources(r.sources)
    else:
        st.markdown(
            "<div class='muted small'>The reasoning step suggested no restrictions for this asset. "
            "Historical restriction patterns from comparable appraisals are shown below.</div>",
            unsafe_allow_html=True,
        )

    if pc.historical_restrictions:
        st.markdown("<div class='sub-h'>Historical restrictions on the closest precedent</div>", unsafe_allow_html=True)
        for item in pc.historical_restrictions:
            st.markdown(f"<div class='ecard'>{html.escape(str(item))}</div>", unsafe_allow_html=True)

    # ---- historical precedent metadata (read-only, clearly separated) ----
    meta_items = [prec_meta.get(cid) for cid in ([pc.closest_precedent_case_id] + list(pc.other_precedents_considered))]
    meta_items = [m for m in meta_items if m and m.available and (m.restriction_components or m.recommendation_class)]
    if meta_items:
        st.markdown("<div class='sub-h'>Historical precedent metadata</div>", unsafe_allow_html=True)
        st.markdown(
            "<p class='muted small'>From historical extracted precedent records — not generated by the reasoning step.</p>",
            unsafe_allow_html=True,
        )
        for m in meta_items:
            chips = "".join(
                f"<span class='statchip'>{html.escape(restriction_label(t))}</span>" for t in m.restriction_components
            )
            rec_line = (
                f"<div class='mh-k'>Historical NICE outcome</div>"
                f"<div><b>{_humanize(m.recommendation_class)}</b></div>"
                if m.recommendation_class
                else ""
            )
            st.markdown(
                f"<div class='meta-hist'><b>{html.escape(m.technology_name or m.case_id)}</b> "
                f"<span class='muted'>({html.escape(m.case_id)})</span>"
                f"{rec_line}"
                + (f"<div class='mh-k'>Restriction components</div><div class='chiprow'>{chips}</div>" if chips else "")
                + f"<div class='mh-k'>Source</div><div class='muted small'>{html.escape(m.source_label)} · {html.escape(m.record_filename or '')}</div>"
                + "</div>",
                unsafe_allow_html=True,
            )


def _assess_precedent_detail(reasoning: Any) -> None:
    pc = reasoning.precedent_comparison
    if not pc.closest_precedent_case_id:
        st.markdown("<div class='warnline'>No precedent was close enough to compare against.</div>", unsafe_allow_html=True)
        return

    band = view.alignment_label(pc.similarity_score)
    band_html = f"<span class='precrow-band'>{html.escape(band)}</span>" if band else ""
    st.markdown(
        f"""
        <div class="precpanel">
          <div class="prec-h">
            <div><span class="prec-name">{html.escape(pc.closest_precedent_asset_name or "unnamed")}</span>
              <span class="precrow-id">{html.escape(pc.closest_precedent_case_id)}</span></div>
            {band_html}
          </div>
          <p class="prec-note">Selected deterministically from retrieval scores — not produced by the LLM.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    a, b, c = st.columns(3, gap="medium")
    _list_col(a, "Similarities", [_humanize(x) for x in pc.similarities], "green")
    _list_col(b, "Differences", pc.differences, "amber")
    _list_col(c, "Historical restrictions", pc.historical_restrictions, "blue")

    if pc.other_precedents_considered:
        st.markdown(
            "<div class='muted small'>Also considered: "
            + ", ".join(f"<span class='mono'>{html.escape(x)}</span>" for x in pc.other_precedents_considered)
            + "</div>",
            unsafe_allow_html=True,
        )

    sm = reasoning.preliminary_recommendation.severity_modifier
    if str(_enum(sm.weight)) not in ("not_assessed", "none"):
        st.markdown(
            f"<div class='sevline'>{_badge('Severity modifier', 'muted')}{_badge(_humanize(sm.weight), 'amber')}"
            f"<span>{html.escape(view.clean_prose(sm.rationale))}</span></div>",
            unsafe_allow_html=True,
        )
    st.markdown(
        f"<div class='narrative'><span class='nlabel'>Reasoning narrative</span>"
        f"<p>{html.escape(view.clean_prose(reasoning.reasoning_narrative))}</p>"
        f"<span class='nrat'>{html.escape(view.clean_prose(reasoning.preliminary_recommendation.rationale))}</span></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 3. ACTIONS & INSIGHTS
# ---------------------------------------------------------------------------

_PRIORITY = {"high": ("High priority", "bad"), "medium": ("Medium priority", "amber"), "low": ("Lower priority", "muted")}


def render_actions(result: Any) -> None:
    reasoning = result.reasoning_output
    packet = result.evidence_packet
    _section_title("Actions & Insights", "What to do next, ordered by importance")

    items = view.action_items(reasoning)
    if not items:
        st.markdown(
            "<p class='muted small'>No actions were derived — the reasoning step "
            "identified no evidence gaps.</p>",
            unsafe_allow_html=True,
        )
        return
    st.markdown(
        "<p class='muted small'>Each action is derived from an identified evidence "
        "gap in the reasoning output.</p>",
        unsafe_allow_html=True,
    )

    by_pri: dict[str, list[dict[str, Any]]] = {"high": [], "medium": [], "low": []}
    for it in items:
        key = str(_enum(it["importance"]))
        by_pri[key if key in by_pri else "low"].append(it)

    for pri, (title, kind) in _PRIORITY.items():
        bucket = by_pri.get(pri) or []
        if not bucket:
            continue
        st.markdown(f"<h3 class='sec'>{title}</h3>", unsafe_allow_html=True)
        for idx, it in enumerate(bucket):
            st.markdown(
                f"<div class='actrow act-{kind}'>"
                f"<div class='act-title'>{html.escape(view.tidy_phrase(it['action']))}</div>"
                f"<div class='act-line'><span class='act-k'>Why it matters</span> "
                f"{html.escape(view.tidy_phrase(it['why']))}</div>"
                f"<div class='act-line'><span class='act-k'>Expected HTA impact</span> "
                f"{html.escape(it['impact'])}</div></div>",
                unsafe_allow_html=True,
            )
            st.button(
                "Explore related evidence  →", key=f"act-{pri}-{idx}",
                on_click=_related_evidence_cb, args=(_keywords_from(it["why"]),),
            )


# ---------------------------------------------------------------------------
# 4. PRECEDENTS
# ---------------------------------------------------------------------------

def render_precedents(result: Any) -> None:
    packet = result.evidence_packet
    reasoning = result.reasoning_output
    prec_meta = st.session_state.get("prec_meta", {})
    _section_title("Precedents", "Comparable NICE appraisals retrieved for this asset")

    if not packet.precedents:
        st.markdown("<div class='warnline'>No precedents were retrieved.</div>", unsafe_allow_html=True)
        return

    compare_case = st.session_state.get("compare_case")
    if compare_case:
        _precedent_comparison_panel(result, compare_case)
        st.divider()

    closest = reasoning.precedent_comparison.closest_precedent_case_id
    for p in packet.precedents:
        is_closest = p.case_id == closest
        band = view.alignment_label(p.final_retrieval_score) or "—"
        matches = "".join(f"<span class='tagpos'>{html.escape(_humanize(m))}</span>" for m in p.matching_features)
        diffs = "".join(f"<span class='tagneg'>{html.escape(d)}</span>" for d in p.differences)
        badge = "<span class='badge badge-blue'>closest match</span>" if is_closest else ""
        st.markdown(
            f"""
            <div class="precrow{' precrow-closest' if is_closest else ''}">
              <div class="precrow-top">
                <div class="precrow-name">{html.escape(p.asset_name or p.case_id)}
                  <span class="precrow-id">{html.escape(p.case_id)}</span> {badge}</div>
                <div class="precrow-band">{html.escape(band)}</div>
              </div>
              {f"<div class='tagwrap'><span class='tagwrap-k'>Key matches</span>{matches}</div>" if matches else ""}
              {f"<div class='tagwrap'><span class='tagwrap-k'>Key differences</span>{diffs}</div>" if diffs else ""}
            </div>
            """,
            unsafe_allow_html=True,
        )
        _precedent_history_block(prec_meta.get(p.case_id))
        st.button(
            "Compare with this asset", key=f"cmp-{p.case_id}",
            on_click=_compare_cb, args=(p.case_id,),
        )


def _precedent_history_block(meta: Any) -> None:
    if meta is None or not getattr(meta, "available", False):
        st.markdown("<div class='muted small'>Historical record not available for this precedent.</div>", unsafe_allow_html=True)
        return
    parts = []
    if meta.recommendation_class:
        parts.append(f"<div class='mh-k'>Historical NICE outcome</div><div><b>{_humanize(meta.recommendation_class)}</b></div>")
        if meta.recommendation_quote:
            parts.append(f"<div class='muted small'>“{html.escape(meta.recommendation_quote)}”</div>")
    if meta.population_restricted is not None:
        parts.append(
            f"<div class='mh-k'>Population restricted vs scope</div><div>{'Yes' if meta.population_restricted else 'No'}</div>"
        )
    if meta.restriction_components:
        chips = "".join(f"<span class='statchip'>{html.escape(restriction_label(t))}</span>" for t in meta.restriction_components)
        parts.append(f"<div class='mh-k'>Restriction components</div><div class='chiprow'>{chips}</div>")
    parts.append(f"<div class='mh-k'>Source</div><div class='muted small'>{html.escape(meta.source_label)}</div>")
    st.markdown(f"<div class='meta-hist'>{''.join(parts)}</div>", unsafe_allow_html=True)


def _precedent_comparison_panel(result: Any, case_id: str) -> None:
    packet = result.evidence_packet
    reasoning = result.reasoning_output
    prec_meta = st.session_state.get("prec_meta", {})
    meta = prec_meta.get(case_id)
    precedent = next((p for p in packet.precedents if p.case_id == case_id), None)
    asset = packet.asset

    head_l, head_r = st.columns([4, 1], vertical_alignment="center")
    with head_l:
        st.markdown(f"#### Comparison — this asset vs {html.escape((precedent.asset_name if precedent else case_id) or case_id)}")
    with head_r:
        st.button("Close", key="cmp-close", on_click=_compare_cb, args=(None,))

    # feature-similarity dimensions (pipeline-derived)
    if precedent and precedent.feature_similarity:
        matched = set(precedent.matching_features or ())
        diffs_join = " ".join(precedent.differences or ()).lower()
        rows = ""
        for dim, val in sorted(precedent.feature_similarity.items()):
            if not isinstance(val, (int, float)):
                continue
            mark = "Match" if dim in matched else ("Differs" if dim in diffs_join else "—")
            rows += (
                f"<tr><td>{html.escape(_humanize(dim))}</td><td>{mark}</td>"
                f"<td>{html.escape(view.alignment_label(val) or '—')}</td></tr>"
            )
        st.markdown(
            "<div class='sub-h'>Structured similarity by dimension</div>"
            "<table class='cmptable'><thead><tr><th>Dimension</th><th>Assessment</th><th>Alignment</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>",
            unsafe_allow_html=True,
        )

    # core parameters, asset vs historical record (both real data)
    if meta and meta.available and meta.parameters:
        param_by_field = {p.field: p for p in meta.parameters}
        rows = ""
        for field_key, label in COMPARISON_FIELDS:
            asset_val = view.asset_field(asset, field_key)
            prec_param = param_by_field.get(field_key)
            prec_val = prec_param.text if prec_param else "—"
            if asset_val == "—" and prec_val == "—":
                continue
            rows += (
                f"<tr><td>{html.escape(label)}</td><td>{html.escape(asset_val)}</td>"
                f"<td>{html.escape(prec_val)}</td></tr>"
            )
        st.markdown(
            "<div class='sub-h'>Core parameters</div>"
            "<p class='muted small'>Left: this asset (company input). Right: historical extracted precedent record.</p>"
            "<table class='cmptable'><thead><tr><th>Parameter</th><th>This asset</th>"
            f"<th>{html.escape(meta.technology_name or case_id)}</th></tr></thead><tbody>{rows}</tbody></table>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='muted small'>No historical parameter record available for a side-by-side comparison.</div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# 5. EVIDENCE
# ---------------------------------------------------------------------------

def render_evidence(result: Any) -> None:
    packet = result.evidence_packet
    _section_title("Evidence", "Retrieved passages, provenance and retrieval quality")

    options = view.evidence_filter_options(packet)
    for key in ("ev_case", "ev_role", "ev_type", "ev_tag"):
        st.session_state.setdefault(key, [])
    st.session_state.setdefault("ev_query", "")

    with st.container(border=True):
        fc1, fc2 = st.columns(2)
        with fc1:
            st.multiselect("Precedent case", options["case_id"], key="ev_case")
            st.multiselect("Source role", options["source_role"], key="ev_role")
        with fc2:
            st.multiselect("Document type", options["document_type"], key="ev_type")
            st.multiselect("Related driver / field", options["driver_tags"], key="ev_tag")
        st.text_input("Search passage text", key="ev_query")
        st.toggle("Show internal identifiers", key="show_ids")
        st.button("Clear filters", on_click=_clear_filters_cb)

    selected = {
        "case_id": st.session_state["ev_case"],
        "source_role": st.session_state["ev_role"],
        "document_type": st.session_state["ev_type"],
        "driver_tags": st.session_state["ev_tag"],
    }
    items = view.filter_evidence(packet, selected)
    query = st.session_state.get("ev_query", "")
    show_ids = st.session_state.get("show_ids", False)
    if query.strip():
        q = query.strip().lower()
        items = [
            it
            for it in items
            if q in (it.text or "").lower()
            or q in str(getattr(it.source, "source_file", "") or "").lower()
            or q in str(getattr(it.source, "section", "") or "").lower()
        ]

    st.caption(f"{len(items)} of {len(packet.retrieved_evidence)} passage(s)")
    for item in items:
        _evidence_expander(item, show_ids)

    if packet.retrieval_warnings:
        st.markdown("<div class='sub-h'>Retrieval warnings</div>", unsafe_allow_html=True)
        for w in packet.retrieval_warnings:
            st.markdown(
                f"<div class='warnline'>⚠ <b>{_humanize(w.category)}</b> — {html.escape(w.message)}</div>",
                unsafe_allow_html=True,
            )

    q = packet.retrieval_quality
    chips = [
        ("Precedents", q.cases_returned),
        ("Passages", q.passages_returned),
        ("Hybrid search", q.hybrid_search_status),
        ("Post-decision excluded", q.excluded_post_decision),
    ]
    st.markdown(
        "<div class='sub-h'>Retrieval quality</div><div class='chiprow'>"
        + "".join(f"<span class='statchip'><b>{v}</b> {k}</span>" for k, v in chips)
        + "</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Raw objects — JSON (judges / debugging)"):
        tabs = st.tabs(["Asset profile", "All evidence", "EvidencePacket", "ReasoningOutput", "VerificationOutput"])
        with tabs[0]:
            st.dataframe(_asset_rows(packet.asset), use_container_width=True, hide_index=True)
        with tabs[1]:
            st.json([e.model_dump(mode="json") for e in packet.retrieved_evidence])
        with tabs[2]:
            st.json(packet.model_dump(mode="json"))
        with tabs[3]:
            st.json(result.reasoning_output.model_dump(mode="json"))
        with tabs[4]:
            st.json(result.verification_output.model_dump(mode="json"))


def _evidence_expander(item: Any, show_ids: bool) -> None:
    src = item.source
    page = f"p.{src.page_start}" if getattr(src, "page_start", None) is not None else ""
    title = f"{item.case_id or '—'} · {src.source_role or src.document_type or 'source'} {page}".strip()
    with st.expander(title):
        st.markdown(html.escape(item.text))
        meta = {
            "Source file": getattr(src, "source_file", None),
            "Section": getattr(src, "section", None),
            "Pages": f"{getattr(src, 'page_start', '?')}–{getattr(src, 'page_end', '?')}",
            "Document type": getattr(src, "document_type", None),
            "Related driver / field": ", ".join(item.driver_tags) if item.driver_tags else None,
            "Related precedent": item.case_id,
        }
        if show_ids:
            meta["chunk_id"] = item.chunk_id
            meta["document_id"] = getattr(src, "document_id", None)
        st.table({k: [v] for k, v in meta.items() if v})


def _evidence_snippet(item: Any) -> None:
    src = item.source
    page = f" · p.{src.page_start}" if getattr(src, "page_start", None) is not None else ""
    st.markdown(
        f"<div class='ecard'><div class='ecard-h'>{_badge(item.case_id or '—', 'blue')}"
        f"<span class='muted small'>{html.escape(str(src.source_role or src.document_type or ''))}{page}</span></div>"
        f"<div class='ecard-b'>{html.escape(item.text)}</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 6. METHODOLOGY
# ---------------------------------------------------------------------------

def render_methodology(result: Any) -> None:
    packet = result.evidence_packet
    reasoning = result.reasoning_output
    verification = result.verification_output
    _section_title("Methodology / About", "How this assessment was produced")

    st.markdown(
        f"<p class='modeline'>Analysis mode: <b>{html.escape(view.analysis_mode_label(reasoning))}</b></p>",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="panel landing">
          <ol>
            <li><b>Evidence retrieval (WS2)</b> — comparable NICE precedents and pre-decision passages from a local LanceDB index.</li>
            <li><b>Deterministic precedent (WS3, code)</b> — the closest precedent is picked in code from retrieval scores; authoritative.</li>
            <li><b>LLM reasoning (WS3)</b> — a preliminary, independent read: drivers, gaps, restrictions, a recommendation. May diverge from the precedent.</li>
            <li><b>Verification checks (WS4)</b> — automated evidence-integrity and consistency checks: claim-to-source resolution, numeric traceability, precedent consistency, duplication / generic-action / unsupported-restriction detection. Not independent clinical validation.</li>
          </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    kb = packet.knowledge_base
    prov = getattr(result, "provenance", {}) or {}
    fb = prov.get("fallback_reason")
    kb_rows = {
        "Analysis mode": view.analysis_mode_label(reasoning),
        "Requested mode": prov.get("requested_mode"),
        "Knowledge base version": getattr(kb, "version", None),
        "Backend": getattr(kb, "backend", None),
        "Embedding model": getattr(kb, "embedding_model", None),
        "Reasoning provider / model": f"{prov.get('actual_reasoning_provider', '?')} · {reasoning.model_used}",
        "Verification provider / model": f"{prov.get('actual_verification_provider', '?')} · {verification.verifier_model_used}",
        "Model fallback used": ("yes — " + fb) if prov.get("fallback_used") else "no",
        "Hybrid search status": packet.retrieval_quality.hybrid_search_status,
    }
    st.table({k: [v] for k, v in kb_rows.items() if v is not None})

    da = getattr(reasoning, "domain_assessment", None)
    if da is not None:
        st.markdown("<div class='sub-h'>WS3 domain assessment (outcome calibration)</div>", unsafe_allow_html=True)
        rows = {
            "Clinical effectiveness": _humanize(da.clinical_effectiveness),
            "Safety": _humanize(da.safety),
            "Economic": _humanize(da.economic),
            "Durability": _humanize(da.durability),
            "Implementation": _humanize(da.implementation),
        }
        st.table({k: [v] for k, v in rows.items()})
    for note in getattr(reasoning, "calibration_notes", []) or []:
        st.markdown(f"<p class='softnote'>WS3 calibration — {html.escape(note)}</p>", unsafe_allow_html=True)

    major = getattr(verification, "major_issues", []) or []
    minor = getattr(verification, "minor_issues", []) or []
    if major or minor:
        st.markdown(
            f"<p class='softnote'>WS4 findings by severity — "
            f"{len(verification.critical_issues)} critical · {len(major)} major · {len(minor)} minor</p>",
            unsafe_allow_html=True,
        )

    with st.expander("How retrieval alignment bands are derived"):
        st.text(view.ALIGNMENT_RULE_TEXT)

    st.markdown("<div class='sub-h'>Deterministic verification checks</div>", unsafe_allow_html=True)
    for c in verification.deterministic_checks:
        mark = "✓" if c.passed else "✕"
        st.markdown(f"<div class='ecard'><b>{mark} {html.escape(c.name)}</b><div class='ecard-b'>{html.escape(c.detail)}</div></div>", unsafe_allow_html=True)

    st.markdown(
        f"<p class='disclaimer'>{html.escape(reasoning.preliminary_recommendation.disclaimer)}</p>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Small render helpers
# ---------------------------------------------------------------------------

def _section_title(title: str, subtitle: str) -> None:
    _page_head(title, subtitle)


def _page_head(title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='pagehead'><h1>{html.escape(title)}</h1>"
        f"<p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def _rule() -> None:
    st.markdown("<hr class='soft'>", unsafe_allow_html=True)


def _badge(text: Any, kind: str) -> str:
    return f"<span class='badge badge-{kind}'>{html.escape(str(text))}</span>"


def _keywords_from(text: str) -> str:
    stop = {"the", "a", "an", "is", "are", "was", "were", "of", "for", "and", "or", "to", "in", "on", "not", "no", "this", "that", "with", "from", "as", "by", "it", "its", "be", "has", "have"}
    words = [w.strip(".,:;()").lower() for w in str(text or "").split()]
    keep = [w for w in words if len(w) > 3 and w not in stop]
    return " ".join(keep[:6])


def _source_tags(sources: Any) -> list[str]:
    """chunk driver-field tags implied by SourceRef notes like 'asset profile field: X'."""
    out: list[str] = []
    for s in sources or []:
        note = str(getattr(s, "note", "") or "")
        if "field:" in note:
            out.append(note.split("field:")[-1].strip())
    return out


def _render_sources(sources: Any) -> None:
    refs = []
    for s in sources or []:
        if getattr(s, "chunk_id", None):
            refs.append(f"chunk `{s.chunk_id}`")
        if getattr(s, "case_id", None):
            refs.append(f"case {s.case_id}")
        if getattr(s, "note", None):
            refs.append(str(s.note))
    if refs:
        st.caption("Source: " + " · ".join(refs))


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


def _asset_rows(asset: Any) -> list[dict[str, str]]:
    data = asset.model_dump(mode="json")
    rows: list[dict[str, str]] = []
    for key, val in data.items():
        if key == "asset_name":
            continue
        rows.append({"Field": key.replace("_", " "), "Value": view.fmt_asset_value(val)})
    return rows


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

def _style() -> None:
    st.markdown(
        """
        <style>
        :root {
          --blue:#2f56d9; --blue-050:#eef1fd;
          --ok:#0f7a52; --ok-050:#e9f4ef;
          --warn:#8a5a00; --warn-050:#f8f1e2;
          --bad:#b3271c; --bad-050:#f8e9e7;
          --ink:#1e2530; --ink-2:#3a4453; --muted:#6b7480; --faint:#98a1ad;
          --line:#e6e9ef; --line-2:#eef1f5; --card:#ffffff; --bg:#f6f7f9;
          /* legacy aliases */
          --blue-soft:var(--blue-050); --ok-soft:var(--ok-050);
          --warn-soft:var(--warn-050); --bad-soft:var(--bad-050);
        }
        .stApp { background:var(--bg); color:var(--ink); }
        .shell { max-width:900px; margin:0 auto; }
        .block-container { padding-top:2rem; }
        h1,h2,h3,h4 { color:var(--ink); }
        .muted { color:var(--muted); }
        .small { font-size:.82rem; }
        .mono { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }

        /* ---- sidebar ---- */
        section[data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
        .brand { font-size:1.5rem; font-weight:800; letter-spacing:.14em; color:var(--blue); line-height:1; }
        .brand-sub { font-size:.7rem; font-weight:700; text-transform:uppercase; letter-spacing:.13em; color:var(--ink-2); margin-top:.25rem; }
        .sb-hint { font-size:.85rem; color:var(--muted); margin-top:1rem; line-height:1.5; }
        .sb-rule { height:1px; background:var(--line); margin:1rem 0; }
        section[data-testid="stSidebar"] [role="radiogroup"] { gap:.15rem; }
        section[data-testid="stSidebar"] [role="radiogroup"] > label {
          padding:.4rem .6rem; border-radius:8px; margin:0; cursor:pointer; }
        section[data-testid="stSidebar"] [role="radiogroup"] > label:hover { background:#f4f6fa; }
        section[data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child { display:none; }
        section[data-testid="stSidebar"] [role="radiogroup"] > label p {
          font-size:.95rem; font-weight:600; color:var(--ink-2); }
        section[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) { background:var(--blue-050); }
        section[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p {
          color:var(--blue); font-weight:700; }

        /* ---- buttons ---- */
        .stButton > button {
          border-radius:8px; padding:.4rem .95rem; font-size:.88rem; font-weight:600;
          border:1px solid var(--line); background:#fff; color:var(--ink); box-shadow:none; }
        .stButton > button:hover { border-color:var(--blue); color:var(--blue); background:#fff; }
        .stButton > button[kind="primary"] { background:var(--blue); border-color:var(--blue); color:#fff; }
        .stButton > button[kind="primary"]:hover { background:#274ac2; border-color:#274ac2; color:#fff; }
        .stButton > button:disabled { opacity:.45; }
        section[data-testid="stSidebar"] .stButton > button { color:var(--muted); font-weight:600; }

        /* ---- run panel chrome ---- */
        .hero { padding:.2rem 0 1rem; }
        .eyebrow { margin:0; color:var(--blue); font-weight:700; letter-spacing:.08em; font-size:.72rem; text-transform:uppercase; }
        .hero h1 { font-size:2rem; margin:.15rem 0 .2rem; letter-spacing:-.01em; }
        .hero .sub { margin:0; color:var(--muted); font-size:1rem; }
        .panel { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:1rem 1.15rem; }
        .landing ol { margin:.3rem 0 .5rem 1.1rem; padding:0; }
        .landing li { margin:.3rem 0; }

        /* ---- page head ---- */
        .pagehead { margin:.2rem 0 1.2rem; padding-bottom:.6rem; border-bottom:1px solid var(--line); }
        .pagehead h1 { font-size:1.6rem; margin:0; font-weight:700; letter-spacing:-.01em; }
        .pagehead p { margin:.2rem 0 0; color:var(--muted); font-size:.9rem; }
        hr.soft { border:0; border-top:1px solid var(--line-2); margin:1.6rem 0; }
        h3.sec { font-size:1.02rem; font-weight:700; color:var(--ink); margin:0 0 .6rem; }

        /* ---- overview: project context ---- */
        .projctx { margin:.1rem 0; }
        .projctx-name { font-size:1.15rem; font-weight:800; color:var(--ink); }
        .projctx-sub { color:var(--muted); font-size:.9rem; margin-top:.1rem; }
        .projctx-domain { display:flex; align-items:baseline; gap:.5rem; flex-wrap:wrap; margin-top:.55rem; }
        .projctx-domain .k { font-size:.7rem; font-weight:700; text-transform:uppercase; letter-spacing:.03em; color:var(--muted); }
        .projctx-domain .v { font-size:.92rem; font-weight:600; color:var(--ink); }
        .projctx-domain .hint { font-size:.75rem; color:var(--faint); font-style:italic; }
        .softnote { font-size:.82rem; color:var(--muted); margin:.5rem 0 0; }

        /* ---- overview: main outcome (the one hero card) ---- */
        .outcome { background:var(--card); border:1px solid var(--line); border-radius:14px;
          padding:1.3rem 1.4rem; border-left:4px solid var(--faint); }
        .outcome-ok { border-left-color:var(--ok); }
        .outcome-warn { border-left-color:var(--warn); }
        .outcome-bad { border-left-color:var(--bad); }
        .outcome-label { font-size:.72rem; font-weight:700; letter-spacing:.04em; text-transform:uppercase; color:var(--muted); }
        .outcome-headline { font-size:1.7rem; font-weight:800; line-height:1.2; margin:.35rem 0 .2rem;
          display:flex; align-items:center; gap:.5rem; }
        .outcome-ok .outcome-headline { color:var(--ok); }
        .outcome-warn .outcome-headline { color:var(--warn); }
        .outcome-bad .outcome-headline { color:var(--bad); }
        .outcome-icon { font-size:1.35rem; }
        .outcome-blurb { margin:.2rem 0 .9rem; font-size:1rem; line-height:1.55; color:var(--ink-2); max-width:56ch; }
        .outcome-foot { display:flex; align-items:center; gap:.55rem; flex-wrap:wrap; font-size:.86rem;
          color:var(--muted); border-top:1px solid var(--line-2); padding-top:.7rem; }
        .of-k { text-transform:uppercase; letter-spacing:.03em; font-size:.7rem; font-weight:700; }
        .of-v { color:var(--ink); font-weight:700; }
        .of-v.of-dim { color:var(--muted); font-weight:600; }
        .of-dot { width:3px; height:3px; border-radius:50%; background:var(--faint); }

        /* ---- overview: why ---- */
        .whygrid { display:grid; grid-template-columns:1fr 1fr; gap:1.6rem; margin:.1rem 0 .3rem; }
        @media (max-width:640px) { .whygrid { grid-template-columns:1fr; gap:.9rem; } }
        .why-h { font-size:.82rem; font-weight:700; color:var(--ok); margin-bottom:.3rem; }
        .why-h-warn { color:var(--warn); }
        .whycol ul { margin:0; padding-left:1.1rem; }
        .whycol li { font-size:.92rem; line-height:1.5; margin:.25rem 0; color:var(--ink-2); }
        .precline { font-size:.88rem; color:var(--muted); margin:.9rem 0 0; }
        .precline b { color:var(--ink); }

        /* ---- overview: strengths & concerns (compact rows, no cards) ---- */
        .sc-h { font-size:.82rem; font-weight:700; text-transform:uppercase; letter-spacing:.03em; color:var(--muted); margin:0 0 .5rem; }
        .sc-wrap { display:flex; flex-direction:column; }
        .sc-row { padding:.55rem 0 .55rem .8rem; border-left:2px solid var(--line); border-bottom:1px solid var(--line-2); }
        .sc-row:last-child { border-bottom:0; }
        .sc-pos { border-left-color:var(--ok); }
        .sc-neg { border-left-color:var(--bad); }
        .sc-title { font-size:.92rem; font-weight:600; color:var(--ink); line-height:1.4; }
        .sc-impact { font-size:.74rem; color:var(--muted); margin-top:.15rem; }

        /* ---- overview: biggest gap (distinct card) ---- */
        .gapcard { background:var(--warn-050); border:1px solid #ecdcbb; border-radius:12px; padding:1rem 1.15rem; }
        .gapcard-label { font-size:.72rem; font-weight:700; text-transform:uppercase; letter-spacing:.04em; color:var(--warn); }
        .gapcard-title { font-size:1.05rem; font-weight:700; color:var(--ink); margin:.3rem 0 .25rem; }
        .gapcard-body { font-size:.9rem; line-height:1.55; color:var(--ink-2); margin:0; }

        /* ---- overview: next action + footer ---- */
        .nextaction { font-size:1.02rem; font-weight:600; color:var(--ink); line-height:1.5;
          border-left:3px solid var(--blue); padding:.15rem 0 .15rem .8rem; margin:.1rem 0 .3rem; }
        .footmeta { font-size:.78rem; color:var(--muted); margin:.2rem 0 .1rem; }
        .footmeta b { color:var(--ink-2); }
        .footmeta-sep { margin:0 .5rem; color:var(--faint); }
        .footnote { font-size:.78rem; color:var(--faint); font-style:italic; margin:.1rem 0 0; }
        .modeline { font-size:.85rem; color:var(--muted); margin:0 0 .8rem; }
        .modeline b { color:var(--ink); }

        /* ---- actions page ---- */
        .actrow { padding:.1rem 0 .7rem .85rem; border-left:2px solid var(--line); margin:.5rem 0 .2rem; }
        .act-bad { border-left-color:var(--bad); }
        .act-amber { border-left-color:var(--warn); }
        .act-muted { border-left-color:var(--faint); }
        .act-title { font-size:1rem; font-weight:700; color:var(--ink); margin-bottom:.3rem; }
        .act-line { font-size:.88rem; line-height:1.5; color:var(--ink-2); margin:.15rem 0; }
        .act-k { font-size:.68rem; font-weight:700; text-transform:uppercase; letter-spacing:.03em; color:var(--muted); margin-right:.4rem; }

        /* ---- precedents page ---- */
        .precrow { padding:.85rem 0; border-bottom:1px solid var(--line-2); }
        .precrow-closest { border-left:2px solid var(--blue); padding-left:.8rem; }
        .precrow-top { display:flex; justify-content:space-between; align-items:baseline; gap:1rem; flex-wrap:wrap; }
        .precrow-name { font-size:1.02rem; font-weight:700; color:var(--ink); }
        .precrow-id { font-size:.75rem; color:var(--faint); font-family:ui-monospace,Menlo,monospace; margin-left:.35rem; }
        .precrow-band { font-size:.78rem; font-weight:700; color:var(--blue); background:var(--blue-050);
          padding:.15rem .55rem; border-radius:999px; white-space:nowrap; }
        .tagwrap { margin-top:.45rem; display:flex; flex-wrap:wrap; gap:.35rem; align-items:center; }
        .tagwrap-k { font-size:.68rem; font-weight:700; text-transform:uppercase; letter-spacing:.03em; color:var(--muted); margin-right:.2rem; }
        .tagpos, .tagneg { font-size:.75rem; padding:.1rem .5rem; border-radius:5px; font-weight:600; }
        .tagpos { background:var(--ok-050); color:var(--ok); }
        .tagneg { background:var(--warn-050); color:var(--warn); }
        .precpanel { padding:.2rem 0 .4rem; }
        .prec-h { display:flex; justify-content:space-between; align-items:baseline; gap:1rem; flex-wrap:wrap; }
        .prec-name { font-size:1.05rem; font-weight:700; }
        .prec-note { margin:.4rem 0 0; font-size:.78rem; color:var(--muted); }

        /* ---- shared sub-sections (Assessment / Actions / Evidence) ---- */
        .sub-h { font-weight:700; font-size:.92rem; color:var(--ink-2); margin:1.3rem 0 .55rem; letter-spacing:normal; text-transform:none; }
        .sub-h.ok { color:var(--ok); } .sub-h.bad { color:var(--bad); }

        .readiness-row { display:flex; align-items:center; gap:.9rem; padding:.45rem 0; border-bottom:1px solid var(--line-2); }
        .readiness-row .rn { flex:0 0 190px; font-weight:600; font-size:.88rem; }
        .rlvl { font-weight:700; font-size:.78rem; padding:.12rem .55rem; border-radius:5px; }

        .kpgrid { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:.5rem; }
        .kp { background:var(--card); border:1px solid var(--line-2); border-radius:10px; padding:.5rem .7rem; display:flex; flex-direction:column; gap:.15rem; }
        .kp-k { font-size:.66rem; text-transform:uppercase; letter-spacing:.03em; color:var(--muted); font-weight:700; }
        .kp-v { font-size:.9rem; font-weight:600; }

        .chiprow { display:flex; flex-wrap:wrap; gap:.4rem; margin:.4rem 0 .2rem; }
        .statchip { background:var(--card); border:1px solid var(--line); border-radius:999px; padding:.2rem .65rem; font-size:.78rem; color:var(--muted); }
        .statchip b { color:var(--ink); margin-right:.25rem; }

        .warnline { background:var(--warn-050); border-left:3px solid var(--warn); border-radius:6px; padding:.4rem .65rem; margin:.3rem 0; font-size:.85rem; }

        .ecard { background:var(--card); border:1px solid var(--line-2); border-radius:10px; padding:.6rem .8rem; margin:.4rem 0; }
        .ecard-h { display:flex; flex-wrap:wrap; gap:.4rem; align-items:center; margin-bottom:.35rem; }
        .ecard-b { font-size:.9rem; line-height:1.5; }
        .drv { background:#eef1f6; color:#465268; border-radius:4px; padding:.05rem .45rem; font-size:.72rem; font-weight:600; margin-right:.25rem; }
        .drv-warn { background:var(--warn-050); color:var(--warn); }

        .ucard { background:var(--card); border:1px solid var(--line-2); border-left:2px solid var(--line); border-radius:8px; padding:.6rem .85rem; margin:.4rem 0; }
        .uc-h { display:flex; flex-wrap:wrap; gap:.3rem; align-items:center; margin-bottom:.3rem; }
        .uc-t { font-weight:600; font-size:.94rem; }
        .uc-b { font-size:.86rem; color:var(--ink-2); line-height:1.5; margin-top:.2rem; }
        .claim-bad { border-left-color:var(--bad); }
        .claim-amber { border-left-color:var(--warn); }
        .claim-muted { border-left-color:var(--faint); }

        .meta-hist { background:#f7f9fc; border:1px solid var(--line); border-radius:10px; padding:.7rem .9rem; margin:.4rem 0 .8rem; }
        .meta-hist .mh-k { font-size:.64rem; font-weight:700; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); margin-top:.4rem; }

        .listcol { background:var(--card); border:1px solid var(--line-2); border-radius:10px; padding:.55rem .8rem; height:100%; }
        .lc-h { display:inline-block; font-size:.66rem; font-weight:700; text-transform:uppercase; letter-spacing:.04em; padding:.1rem .45rem; border-radius:5px; margin-bottom:.35rem; }
        .listcol ul { margin:0; padding-left:1.05rem; }
        .listcol li { font-size:.85rem; margin:.2rem 0; }

        .sevline { display:flex; align-items:center; gap:.4rem; flex-wrap:wrap; font-size:.85rem; margin:.8rem 0 .2rem; }
        .narrative { background:var(--card); border:1px solid var(--line-2); border-left:3px solid var(--faint); border-radius:10px; padding:.7rem .95rem; margin:.7rem 0 .2rem; }
        .narrative .nlabel { font-size:.64rem; font-weight:700; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); }
        .narrative p { margin:.3rem 0 .35rem; font-size:.92rem; line-height:1.55; }
        .narrative .nrat { font-size:.8rem; color:var(--muted); }

        .cmptable { width:100%; border-collapse:collapse; font-size:.84rem; margin:.2rem 0 .6rem; }
        .cmptable th, .cmptable td { text-align:left; padding:.4rem .55rem; border-bottom:1px solid var(--line-2); vertical-align:top; }
        .cmptable th { color:var(--muted); font-size:.68rem; text-transform:uppercase; letter-spacing:.03em; }

        .badge { display:inline-block; border-radius:5px; padding:.05rem .42rem; font-size:.7rem; font-weight:700; }
        .badge-blue { background:var(--blue-050); color:var(--blue); }
        .badge-green { background:var(--ok-050); color:var(--ok); }
        .badge-amber { background:var(--warn-050); color:var(--warn); }
        .badge-red { background:var(--bad-050); color:var(--bad); }
        .badge-muted { background:#eceef2; color:#4c5563; }

        [data-testid="stExpander"] { border:1px solid var(--line-2); border-radius:10px; }
        [data-testid="stExpander"] summary { font-size:.86rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
