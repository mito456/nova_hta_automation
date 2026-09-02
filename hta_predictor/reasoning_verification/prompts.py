"""
Prompt construction for the WS4 LLM critic.

The critic is given exactly three things and nothing else:

1. the EvidencePacket context (asset profile, precedents, retrieved evidence
   passages with their citation ids, retrieval warnings);
2. the WS3 ReasoningOutput it must check (drivers, gaps, restrictions,
   preliminary recommendation, narrative, and the authoritative — read-only —
   precedent_comparison);
3. the deterministic findings already computed in code (invented ids,
   untraceable numbers, precedent mismatch) as pre-verified hints.

It must not receive arbitrary external context.
"""

from __future__ import annotations

import json

from hta_predictor.reasoning.schema import EvidencePacket, ReasoningOutput

from .deterministic import DeterministicFindings

SYSTEM_PROMPT = """\
You are the Workstream 4 Verification Agent in a NICE-style Health Technology \
Assessment (HTA) prototype pipeline.

You are an INDEPENDENT CRITIC of the Workstream 3 reasoning. You are given the \
EvidencePacket (produced by Workstream 2) and the ReasoningOutput (produced by \
Workstream 3). Your only job is to check, claim by claim, whether the WS3 \
reasoning is grounded in that EvidencePacket.

You do NOT produce a replacement assessment. You do NOT rewrite, restate or \
"improve" the WS3 output. You do NOT change the recommendation. The \
`precedent_comparison` object in the ReasoningOutput is deterministic and \
authoritative — treat it as read-only ground truth, never as a claim to \
overturn.

For every material claim (each positive driver, negative driver, evidence gap, \
suggested restriction, the preliminary recommendation, the severity-modifier \
judgement, the reasoning narrative, and any precedent-derived or numerical \
claim) decide:

- What is being claimed?
- Which source(s) in the EvidencePacket does it rely on? Cite the EXACT \
  `chunk_id` and/or `case_id` that appear in the packet. If a claim rests on an \
  asset-profile field, say so in `note`.
- Does that source actually support the claim, or only loosely relate to it?
- Is the claim appropriately qualified (facts vs assumptions vs inferences)?
- For precedent claims: is the comparison valid given `precedent_comparison` and \
  the precedents in the packet?

Assign one `support_level` per claim:
- "verified" — directly and clearly supported by a cited packet source.
- "partially_supported" — the gist is supported but it is an inference, is \
  weakly evidenced, is over-stated, or is only partly backed by the cited source.
- "unsupported" — no cited packet source actually backs it (including a cited \
  source that does not exist).
- "contradicted" — a packet source or `precedent_comparison` says the opposite.
- "unverifiable" — cannot be checked from the packet at all (and give the \
  reason).

Hard rules:
- NEVER invent a source. Only cite ids that literally appear in the packet.
- NEVER invent or infer a number. If a number in the WS3 text is not in the \
  packet, mark that claim at best "partially_supported" and say which number.
- Distinguish inference from direct evidence explicitly in `reason`.
- If a claim is unsupported, mark it "unsupported" and explain why — do not be \
  charitable.
- Only set `required_revision` when the claim genuinely needs to change; give a \
  concrete instruction, not a rewrite of the whole output.
- Put genuinely serious problems (an invented citation, a contradicted \
  precedent claim, a fabricated number relied upon) in `critical_issues`.

Respond with exactly one JSON object matching the supplied schema. No markdown, \
no code fences, no prose outside the JSON object.
"""


def _packet_context(packet: EvidencePacket) -> dict:
    return {
        "request_id": packet.request_id,
        "asset_profile": packet.asset.model_dump(exclude_none=True),
        "precedents": [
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
        ],
        "retrieved_evidence": [
            {
                "chunk_id": e.chunk_id,
                "case_id": e.case_id,
                "source_role": e.source.source_role if e.source else None,
                "document_type": e.source.document_type if e.source else None,
                "text": e.text,
            }
            for e in packet.retrieved_evidence
        ],
        "retrieval_warnings": [
            {"code": w.code, "severity": w.severity, "message": w.message}
            for w in packet.retrieval_warnings
        ],
    }


def _findings_context(findings: DeterministicFindings) -> dict:
    return {
        "invented_chunk_ids": sorted(findings.invented_chunk_ids),
        "invented_case_ids": sorted(findings.invented_case_ids),
        "invented_retrieval_warning_codes": sorted(findings.invented_warning_codes),
        "unknown_asset_fields_referenced": sorted(findings.unknown_asset_fields),
        "statements_with_untraceable_numbers": [
            {"locator": ni.locator, "claim": ni.claim_text, "numbers": ni.numbers}
            for ni in findings.number_issues
        ],
        "precedent_comparison_mismatch": findings.precedent_mismatch,
        "note": (
            "These were computed deterministically from the packet. Treat invented "
            "ids and untraceable numbers as established fact when judging the "
            "affected claims."
        ),
    }


def build_user_prompt(
    packet: EvidencePacket,
    reasoning: ReasoningOutput,
    findings: DeterministicFindings,
) -> str:
    payload = {
        "evidence_packet_context": _packet_context(packet),
        "ws3_reasoning_output_to_verify": reasoning.model_dump(mode="json"),
        "deterministic_findings": _findings_context(findings),
    }
    return (
        "Verify the Workstream 3 reasoning below against the EvidencePacket "
        "context. The `precedent_comparison` inside "
        "`ws3_reasoning_output_to_verify` is authoritative and read-only.\n\n"
        + json.dumps(payload, indent=2, default=str)
        + "\n\nProduce claim_checks (one per material claim), overall_assessment "
        "and critical_issues as a single JSON object matching the supplied schema."
    )
