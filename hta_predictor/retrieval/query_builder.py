"""Deterministic, risk-focused query generation."""

from __future__ import annotations

from collections.abc import Iterable

from .contracts import AssetInput, RetrievalQuery


def build_queries(asset: AssetInput, differences: Iterable[str] = ()) -> tuple[RetrievalQuery, ...]:
    queries: list[RetrievalQuery] = []
    def available(value: object) -> bool:
        return getattr(value, "value", None) is not None or getattr(value, "status", "not_available") != "not_available"

    def add(query_type: str, query: str, fields: tuple[str, ...]) -> None:
        if query and query not in {item.query for item in queries}:
            queries.append(RetrievalQuery(query=query, query_type=query_type, fields=fields))
    add("precedent", f"{asset.target_population.value or 'obesity'} {asset.mechanism.value or ''}".strip(), ("target_population", "mechanism"))
    if available(asset.weight_regain_assumption):
        add("durability", "weight regain treatment discontinuation long-term follow-up", ("weight_regain_assumption", "trial_follow_up"))
    if available(asset.treatment_duration):
        add("treatment_duration", "treatment duration stopping rules response thresholds", ("treatment_duration", "stopping_rule"))
    if available(asset.comparator):
        add("comparator", "comparator relevance indirect treatment comparison", ("comparator",))
    if available(asset.annual_price) or available(asset.icer):
        add("economic", "ICER uncertainty economic modelling assumptions", ("annual_price", "icer"))
    if available(asset.specialist_service_requirement):
        add("implementation", "specialist weight-management service implementation", ("specialist_service_requirement",))
    if available(asset.safety_profile):
        add("safety", "long-term safety cardiovascular outcomes", ("safety_profile",))
    for difference in differences:
        add("precedent", difference.strip(), ("precedent_difference",))
    return tuple(queries)


build_focused_queries = build_queries