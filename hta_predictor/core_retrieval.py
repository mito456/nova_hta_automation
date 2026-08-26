"""Page retrieval driven by the tier-1 extraction contract.

The previous M3 selected pages with one global keyword score, then took the top
N. That starves the rarer parameters: pages about ICERs outscore pages about
adverse events, so safety_profile came back empty for all five appraisals.

Here each of the 15 core parameters gets its OWN ranked shortlist. A page can
serve several parameters; the union is what the extractor reads. Retrieval is
also restricted to pre-decision documents (company submission, EAG report,
scope), because sourcing a feature from published guidance is target leakage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Stages whose content precedes any committee view.
PRE_DECISION_STAGES = frozenset({
    "pre_referral", "scoping", "submission", "clarification",
    "eag_assessment", "technical_engagement",
})

# One pattern group per tier-1 parameter. Weighted: a strong cue scores 3,
# a supporting cue 1.
CORE_CUES: dict[str, tuple[tuple[str, int], ...]] = {
    "development_phase": ((r"\bphase\s*(?:III|3|II|2)\b.{0,60}(randomi|placebo|double)", 5),
                          (r"was a phase\s*(?:III|3)", 5), (r"trial design\b", 2)),
    "mechanism": ((r"mechanism of action", 5),
                  (r"(?:is a|acts as a).{0,40}(receptor agonist|analogue)", 5),
                  (r"selectively binds to and activates", 4)),
    "target_population": ((r"decision problem addressed in|table \d+:?\s*the decision problem", 5),
                          (r"population\s*\n.{0,40}adults who have a BMI", 4),
                          (r"anticipated to benefit most", 3)),
    "bmi_threshold": ((r"BMI\s*[≥>]=?\s*3[05](?:\.0)?\s*(?:kg|mg)/", 4),
                      (r"inclusion criteria", 3),
                      (r"indicated as an adjunct to a reduced[- ]calorie diet", 4)),
    "comorbidities": ((r"weight[- ]related comorbidit(?:y|ies)\s*\(?(?:treated|such as)", 5),
                      (r"hypertension, dyslipidaemia, obstructive sleep apnoea", 5),
                      (r"baseline comorbidities", 3)),
    "comparator": ((r"comparator\(s\)", 5), (r"table \d+:?\s*the decision problem", 4),
                   (r"is not (?:a )?relevant comparator", 3)),
    "mean_weight_loss": ((r"co-?primary end ?point", 5),
                         (r"mean (?:body )?weight,?\s*%", 5),
                         (r"change from baseline to week \d+", 4)),
    "trial_follow_up": ((r"treatment was continued for an additional", 5),
                        (r"dose[- ]escalation period", 4),
                        (r"summary of .{0,20}study methodology", 4)),
    "safety_profile": ((r"safety summary|summary of adverse events", 5),
                       (r"most common adverse events reported in", 5),
                       (r"were the most frequently reported AEs", 5),
                       (r"gastrointestinal disorders", 3)),
    "treatment_duration": ((r"average cost of a course of treatment", 5),
                           (r"maximum (?:treatment )?duration|duration of \d+ years", 4),
                           (r"treatment stopping rules", 3)),
    "weight_regain_assumption": ((r"assumptions regarding patient weight regain", 5),
                                 (r"return to baseline (?:values|weight)", 4),
                                 (r"catch-?up rate", 4)),
    "annual_price": ((r"list price and average cost", 5),
                     (r"annual treatment costs", 5),
                     (r"presentation: £", 4), (r"per pack", 2)),
    "icer": ((r"base[- ]case results", 5), (r"ICER\s*\(£/QALY\)", 5),
             (r"(?:mean )?(?:probabilistic )?ICER was", 5),
             (r"per QALY gained", 3)),
    "specialist_service_requirement": ((r"prescribed in secondary care by a specialist", 5),
                                       (r"specialist (?:multidisciplinary )?tier 3", 4),
                                       (r"tier 3 (?:weight management )?service", 3)),
    "stopping_rule": ((r"stopping rule may be applied|a stopping rule", 5),
                      (r"not lost at least 5%", 5),
                      (r"after 6 months on the", 4)),
}
COMPILED = {k: tuple((re.compile(p, re.I), w) for p, w in v) for k, v in CORE_CUES.items()}


@dataclass
class PageHit:
    document_id: str
    page_number: int
    score: int
    parameters: list[str] = field(default_factory=list)


def score_page(text: str) -> dict[str, int]:
    """Score one page against every core parameter."""
    out: dict[str, int] = {}
    for param, cues in COMPILED.items():
        s = sum(w for rx, w in cues if rx.search(text))
        if s:
            out[param] = s
    return out


def select_pages(
    pages: list[dict],
    per_parameter: int = 5,
    min_score: int = 4,
    pre_decision_only: bool = True,
) -> tuple[list[PageHit], dict[str, list[int]]]:
    """Rank pages per parameter, then return the union.

    *pages* rows need ``document_id``, ``page_number``, ``text`` and ``stage``.
    Returns (selected pages in document order, {parameter: [page numbers]}) so
    the caller can see which parameters have no candidate pages at all - that
    is the signal to record ``not_reported`` rather than to guess.
    """
    scored: dict[tuple[str, int], dict[str, int]] = {}
    keep: dict[tuple[str, int], str] = {}
    for row in pages:
        if pre_decision_only and row.get("stage") not in PRE_DECISION_STAGES:
            continue
        text = row.get("text") or ""
        if len(text.strip()) < 200:
            continue
        s = score_page(text)
        if s:
            key = (row["document_id"], row["page_number"])
            scored[key] = s
            keep[key] = text

    by_param: dict[str, list[int]] = {}
    chosen: dict[tuple[str, int], set[str]] = {}
    for param in CORE_CUES:
        ranked = sorted(
            ((k, v[param]) for k, v in scored.items() if v.get(param, 0) >= min_score),
            key=lambda kv: (-kv[1], kv[0][1]),
        )[:per_parameter]
        by_param[param] = [k[1] for k, _ in ranked]
        for k, _ in ranked:
            chosen.setdefault(k, set()).add(param)

    hits = [
        PageHit(document_id=k[0], page_number=k[1],
                score=sum(scored[k].values()), parameters=sorted(v))
        for k, v in chosen.items()
    ]
    hits.sort(key=lambda h: (h.document_id, h.page_number))
    return hits, by_param
