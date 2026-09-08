"""
Deterministic precedent comparison.

Per the hybrid design: picking the closest precedent and summarising its
similarities/differences/historical restrictions is a straightforward
"read the highest-scoring row" operation on data Workstream 2 already
computed (final_retrieval_score / feature_similarity). Doing this in
plain code — rather than asking the LLM to re-derive it — removes a
whole class of hallucination risk and keeps the comparison reproducible.

The LLM only reasons about *why* the differences matter (drivers, gaps,
restrictions, recommendation), using this object as grounding context.
"""

from __future__ import annotations

from .schema import EvidencePacket, PrecedentComparison


def build_precedent_comparison(packet: EvidencePacket) -> PrecedentComparison:
    if not packet.precedents:
        return PrecedentComparison(
            closest_precedent_case_id=None,
            closest_precedent_asset_name=None,
            similarity_score=None,
            historical_recommendation_class=None,
            historical_recommendation_rationale=None,
            similarities=[],
            differences=[],
            historical_restrictions=[],
            other_precedents_considered=[],
        )

    def sort_key(p):
        # Prefer explicit rank if given (lower is better); fall back to
        # final_retrieval_score (higher is better).
        if p.rank is not None:
            return (0, p.rank)
        score = p.final_retrieval_score if p.final_retrieval_score is not None else -1.0
        return (1, -score)

    ranked = sorted(packet.precedents, key=sort_key)
    closest = ranked[0]
    others = [p.case_id for p in ranked[1:]]

    return PrecedentComparison(
        closest_precedent_case_id=closest.case_id,
        closest_precedent_asset_name=closest.asset_name,
        similarity_score=closest.final_retrieval_score,
        historical_recommendation_class=getattr(closest, "recommendation_class", None),
        historical_recommendation_rationale=getattr(closest, "recommendation_rationale", None),
        similarities=list(closest.matching_features),
        differences=list(closest.differences),
        historical_restrictions=list(closest.historical_restrictions),
        other_precedents_considered=others,
    )
