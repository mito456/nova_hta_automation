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
    differences = [f"{case.get('asset_name', '')} {case.get('evidence_maturity', '')}" for _, case, _ in top[:3]]
    queries = build_queries(normalized, differences)
    lists = []
    excluded = 0
    for query in queries:
        results = store.search_evidence(query.query, {"case_ids": [case.get("case_id") for _, case, _ in top], "is_pre_decision": True}, evidence_per_query, "hybrid")
        excluded += len(store.search_evidence(query.query, {"case_ids": [case.get("case_id") for _, case, _ in top], "is_pre_decision": False}, evidence_per_query, "keyword"))
        lists.append(results)
    precedents = [Precedent(rank=index, case_id=case.get("case_id"), asset_name=case.get("asset_name", ""), recommendation_class=case.get("recommendation_class"), structured_similarity=score, semantic_relevance=score, source_quality=float(case.get("source_quality", 0)), final_retrieval_score=score, feature_similarity=similarity["feature_similarity"], matching_features=tuple(_matching_features(similarity["feature_similarity"])), differences=tuple(_differences(normalized, case)), historical_restrictions=tuple(case.get("restriction_labels", ())), source_references=tuple()) for index, (score, case, similarity) in enumerate(top, 1)]
    warnings = _warnings(normalized, lists, excluded)
    return build_packet(request_id or str(uuid4()), normalized, queries, precedents, lists, warnings=warnings, excluded_post_decision=excluded)


def _matching_features(scores):
    return tuple(name for name, score in sorted(scores.items()) if score >= 0.7)


def _differences(asset, case):
    differences = []
    if asset.comparator.value and not case.get("comparator"):
        differences.append("Comparator information is unavailable in the precedent")
    if asset.weight_regain_assumption.value and not case.get("raw_record", {}).get("core_parameters", {}).get("weight_regain_assumption", {}).get("value"):
        differences.append("Durability evidence is less mature or unavailable")
    return differences


def _warnings(asset, evidence_lists, excluded):
    warnings = []
    if asset.icer.value is None:
        warnings.append(RetrievalWarning(category="UNVALIDATED_ICER", message="ICER is unavailable or unvalidated for the input asset"))
    if asset.stopping_rule.value is None:
        warnings.append(RetrievalWarning(category="MISSING_STOPPING_RULE", message="Stopping rule is not reported for the input asset"))
    if asset.weight_regain_assumption.value is None:
        warnings.append(RetrievalWarning(category="LIMITED_DURABILITY", message="Weight-regain or long-term durability information is not reported"))
    if asset.specialist_service_requirement.value is None:
        warnings.append(RetrievalWarning(category="MISSING_SPECIALIST_SERVICE_REQUIREMENT", message="Specialist service requirement is not reported"))
    if not any(evidence_lists):
        warnings.append(RetrievalWarning(category="NO_RELEVANT_PASSAGES", message="No relevant pre-decision evidence passages were retrieved"))
    if excluded:
        warnings.append(RetrievalWarning(category="POST_DECISION_CONTENT_EXCLUDED", message=f"Excluded {excluded} post-decision passages"))
    return tuple(warnings)


orchestrate = retrieve