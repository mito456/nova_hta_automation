"""End-to-end retrieval orchestration."""

from __future__ import annotations

from uuid import uuid4

from .contracts import Precedent, RetrievalWarning
from .normalisation import normalize_asset
from .packet_builder import build_packet
from .query_builder import build_queries
from .similarity import calculate_similarity


def retrieve(asset, store, *, request_id: str | None = None, case_limit: int = 50, evidence_per_query: int = 10):
    normalized = normalize_asset(asset)
    cases = store.find_cases({"therapy_area": "obesity_weight_management"}, case_limit)
    ranked = []
    for case in cases:
        similarity = calculate_similarity(normalized, case)
        ranked.append((similarity["structured_similarity"], case, similarity))
    ranked.sort(key=lambda item: (-item[0], str(item[1].get("case_id", ""))))
    top = ranked[:5]
    case_ids = [case.get("case_id") for _, case, _ in top]
    differences = [f"{case.get('asset_name', '')} {case.get('evidence_maturity', '')}" for _, case, _ in top[:3]]
    queries = build_queries(normalized, differences)

    lists = []
    candidate_ids: set[str] = set()
    excluded_ids: set[str] = set()
    methods_seen: set[str] = set()
    embedding_provider = "hashing-v1"
    embeddings_semantic = False
    keyword_algorithm = "none"
    for query in queries:
        results = store.search_evidence(
            query.query, {"case_ids": case_ids, "is_pre_decision": True}, evidence_per_query, "hybrid"
        )
        lists.append(results)
        for passage in results:
            chunk_id = getattr(passage, "chunk_id", None)
            if chunk_id:
                candidate_ids.add(chunk_id)
            rmeta = getattr(passage, "retrieval", None) or {}
            for method in rmeta.get("methods", ()) or ():
                methods_seen.add(str(method))
            if rmeta.get("embedding_provider"):
                embedding_provider = rmeta["embedding_provider"]
            embeddings_semantic = embeddings_semantic or bool(rmeta.get("embedding_is_semantic"))
            if rmeta.get("keyword_algorithm") and rmeta["keyword_algorithm"] != "none":
                keyword_algorithm = rmeta["keyword_algorithm"]
        # Count the passages the post-decision filter actually removes, by
        # unique chunk_id — never queries x top_k (NOVA hardening FIX 1.2).
        for passage in store.search_evidence(
            query.query, {"case_ids": case_ids, "is_pre_decision": False}, evidence_per_query, "keyword"
        ):
            chunk_id = getattr(passage, "chunk_id", None)
            if chunk_id:
                excluded_ids.add(chunk_id)

    precedents = [
        Precedent(
            rank=index,
            case_id=case.get("case_id"),
            asset_name=case.get("asset_name", ""),
            recommendation_class=case.get("recommendation_class"),
            recommendation_rationale=case.get("recommendation_rationale"),
            structured_similarity=score,
            semantic_relevance=score,
            source_quality=float(case.get("source_quality", 0)),
            final_retrieval_score=score,
            feature_similarity=similarity["feature_similarity"],
            matching_features=tuple(_matching_features(similarity["feature_similarity"])),
            differences=tuple(_differences(normalized, case, similarity["feature_similarity"])),
            historical_restrictions=tuple(case.get("restriction_labels", ())),
            source_references=tuple(),
        )
        for index, (score, case, similarity) in enumerate(top, 1)
    ]

    warnings = _asset_evidence_gaps(normalized)
    notes: tuple[str, ...] = ()
    if not any(lists):
        notes = ("No pre-decision evidence passages were retrieved for this asset.",)
    diagnostics = {
        "queries_executed": len(queries),
        "candidate_passages_seen": len(candidate_ids),
        "unique_passages_excluded_post_decision": len(excluded_ids),
        "semantic_retrieval_used": embeddings_semantic,
        "keyword_retrieval_used": "bm25" in methods_seen,
        "embedding_provider": embedding_provider,
        "keyword_algorithm": keyword_algorithm,
        "notes": notes,
    }
    return build_packet(
        request_id or str(uuid4()),
        normalized,
        queries,
        precedents,
        lists,
        warnings=warnings,
        diagnostics=diagnostics,
    )


def _matching_features(scores):
    return tuple(name for name, score in sorted(scores.items()) if score is not None and score >= 0.7)


_FEATURE_LABELS = {
    "population": "target population",
    "clinical": "clinical profile (mechanism / weight loss)",
    "comparator": "comparator",
    "economic": "economic case (price / ICER)",
    "implementation": "service and implementation model",
    "duration": "treatment duration / trial follow-up",
    "evidence_maturity": "evidence maturity",
}


def _num(value):
    raw = getattr(value, "value", value)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _differences(asset, case, feature_similarity):
    """Precedent-specific, evidence-based differences (FIX 1.5).

    Driven by this precedent's own per-feature similarity scores and recorded
    parameters, so two different precedents produce different difference lists.
    When nothing is materially weak we say so, rather than repeating a generic
    line.
    """
    differences: list[str] = []

    for feature, score in sorted((feature_similarity or {}).items()):
        if score is None or score >= 0.4:
            continue
        label = _FEATURE_LABELS.get(feature, feature.replace("_", " "))
        differences.append(f"Weaker match on {label} (feature similarity {score:.2f})")

    if getattr(asset.comparator, "value", None) and not case.get("comparator"):
        differences.append("Precedent has no recorded comparator to align the input asset against")

    asset_follow_up = _num(getattr(asset, "trial_follow_up", None))
    case_follow_up = _num(case.get("trial_follow_up_weeks"))
    if asset_follow_up is not None and case_follow_up and abs(asset_follow_up - case_follow_up) >= 26:
        differences.append(
            f"Trial follow-up differs materially ({asset_follow_up:g} vs {case_follow_up:g} weeks)"
        )

    if getattr(asset, "icer", None) is not None and getattr(asset.icer, "value", None) is None and not case.get("icer"):
        differences.append("Neither the input asset nor this precedent has a validated ICER on record")

    if not differences:
        differences.append("No materially weak feature dimension; remaining differences are minor")

    return differences


def _asset_evidence_gaps(asset):
    """Genuine gaps in the *input asset's* evidence base only.

    Pipeline diagnostics (excluded-passage counts, "no passages retrieved",
    fallback events) are NOT returned here — they go to RetrievalDiagnostics
    and never reach reasoning (NOVA hardening FIX 1.1).
    """
    warnings = []
    if asset.icer.value is None:
        warnings.append(RetrievalWarning(category="UNVALIDATED_ICER", message="ICER is unavailable or unvalidated for the input asset"))
    if asset.stopping_rule.value is None:
        warnings.append(RetrievalWarning(category="MISSING_STOPPING_RULE", message="Stopping rule is not reported for the input asset"))
    if asset.weight_regain_assumption.value is None:
        warnings.append(RetrievalWarning(category="LIMITED_DURABILITY", message="Weight-regain or long-term durability information is not reported"))
    if asset.specialist_service_requirement.value is None:
        warnings.append(RetrievalWarning(category="MISSING_SPECIALIST_SERVICE_REQUIREMENT", message="Specialist service requirement is not reported"))
    return tuple(warnings)


orchestrate = retrieve
