"""
Prompt construction for the LLM half of Workstream 3 (drivers, gaps,
suggested restrictions, preliminary recommendation, narrative).

The precedent_comparison block itself is NOT asked of the LLM — it is
computed deterministically in precedent.py and handed to the model only
as read-only context.
"""

from __future__ import annotations

import json

from .schema import EvidencePacket, PrecedentComparison

# Report section 8: Recommended Prompt Rules — reproduced verbatim as
# hard constraints, not paraphrased into something looser.
PROMPT_RULES = """\
Recommended prompt rules (must follow exactly):
- Use only the supplied asset profile and evidence packet.
- Cite every factual claim (reference a chunk_id and/or case_id in `sources`).
- Clearly distinguish facts, assumptions and inferences.
- Do not invent unavailable values.
- Use "not available" / evidence_status "not_available" or "missing" where evidence is missing.
- Describe restrictions as suggestions, not confirmed requirements (use inference_status honestly).
- Return only the required JSON structure via the tool call — no prose outside the tool call.
"""

# PMG36 ("NICE health technology evaluations: the manual", Chapter 6 —
# Committee recommendations) alignment rules. These are added as
# additional hard constraints, not a replacement for PROMPT_RULES above.
# Source: https://www.nice.org.uk/process/pmg36/chapter/committee-recommendations-2
PMG36_ALIGNMENT_RULES = """\
PMG36 (NICE manual, Chapter 6) alignment rules:
- Evidence sufficiency test: before treating a driver as strong, judge whether the
  underlying evidence has sufficient quality, quantity and consistency (PMG36 6.1-6.2).
  Where it does not, this is an evidence_gap or a lower `evidence_status`, not a
  confidently-stated driver.
- Severity modifier: consider whether the asset profile plausibly falls in a QALY
  shortfall band that could justify a NICE severity weight of 1.2x or 1.7x
  (PMG36 Ch.6, replacing the old end-of-life criteria). Set
  `preliminary_recommendation.severity_modifier.weight` to "1.2x", "1.7x", "none", or
  "not_assessed" if the packet has no basis to judge condition severity/QALY shortfall,
  and always give a rationale. Never assert a specific QALY shortfall number — you do
  not have the model to calculate one; only reason qualitatively from what is supplied.
- Managed access: if the profile looks plausibly cost-effective at the likely price but
  the evidence is currently too uncertain to be confident (rather than clearly
  insufficient or clearly unfavourable), prefer `preliminary_recommendation.category =
  "managed_access"` over "recommended_only_in_research_or_with_special_arrangements",
  and say in the rationale what evidence a managed access period would need to generate.
- Uncertainty must be described, not just flagged: for every negative driver or gap
  drawn from a retrieval warning, state in `likely_impact` how it could affect the
  committee's confidence in the evidence base, not only that data is missing.
- When more than one precedent is closely comparable, and the profile suggests the
  asset is one of several similar options, note in `reasoning_narrative` that a
  committee may consider comparative cost when choosing between similar technologies
  (PMG36 6.3) — do not assume the closest precedent alone decides the outcome.
"""

SYSTEM_PROMPT = f"""\
You are the Workstream 3 HTA Reasoning Agent in a NICE-style Health \
Technology Assessment (HTA) prototype pipeline.

Role: You receive a controlled EvidencePacket (asset profile, ranked \
historical NICE precedents, retrieved evidence passages, retrieval \
warnings) and produce a preliminary, explainable interpretation: \
positive and negative decision drivers, evidence gaps, suggested \
restrictions, and a preliminary recommendation.

You are NOT Workstream 4. You do not validate your own citations, you \
do not claim your output is an official NICE decision, and you do not \
present assumptions as observed evidence. Your recommendation is \
preliminary and will be checked afterward.

{PROMPT_RULES}

{PMG36_ALIGNMENT_RULES}

Distinguish source roles when weighing evidence: company claims are the \
company's own assertions (assign lower evidentiary weight when \
uncorroborated), NICE committee judgements and EAG critiques carry more \
weight for how NICE is likely to reason, and final NICE recommendation \
passages describe outcomes for OTHER appraisals (precedent), not this \
theoretical asset.

Call the `submit_reasoning_output` tool exactly once with your complete \
answer. Do not include any explanation outside the tool call.
"""


def build_user_prompt(packet: EvidencePacket, precedent_comparison: PrecedentComparison) -> str:
    """Assemble the grounding context handed to the LLM: the asset
    profile, the retrieved evidence passages (with citation metadata),
    retrieval warnings, and the deterministically-computed precedent
    comparison (for context only — do not ask the model to recompute it)."""

    asset_json = packet.asset.model_dump(exclude_none=True)

    evidence_items = []
    for item in packet.retrieved_evidence:
        evidence_items.append(
            {
                "chunk_id": item.chunk_id,
                "case_id": item.case_id,
                "text": item.text,
                "source_role": item.source.source_role,
                "document_type": item.source.document_type,
                "section": item.source.section,
                "page_start": item.source.page_start,
                "page_end": item.source.page_end,
                "driver_tags": item.driver_tags,
            }
        )

    warnings = [w.model_dump() for w in packet.retrieval_warnings]

    precedents_summary = [
        {
            "case_id": p.case_id,
            "asset_name": p.asset_name,
            "recommendation_class": p.recommendation_class,
            "final_retrieval_score": p.final_retrieval_score,
            "matching_features": p.matching_features,
            "differences": p.differences,
            "historical_restrictions": p.historical_restrictions,
        }
        for p in packet.precedents
    ]

    payload = {
        "request_id": packet.request_id,
        "asset_profile": asset_json,
        "precedent_comparison_already_computed": precedent_comparison.model_dump(),
        "all_precedents_in_packet": precedents_summary,
        "retrieved_evidence_passages": evidence_items,
        "retrieval_warnings": warnings,
    }

    return (
        "Here is the EvidencePacket context. The precedent_comparison "
        "field is already finalised by upstream code — use it as "
        "context but do not restate or alter it.\n\n"
        + json.dumps(payload, indent=2, default=str)
        + "\n\nProduce positive_drivers, negative_drivers, evidence_gaps, "
        "suggested_restrictions, preliminary_recommendation and "
        "reasoning_narrative via the submit_reasoning_output tool."
    )
