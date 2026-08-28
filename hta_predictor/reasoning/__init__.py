"""
workstream3 — HTA Reasoning Agent (Workstream 3)

Consumes an EvidencePacket produced by Workstream 2 and produces a
ReasoningOutput: precedent comparison, positive/negative drivers,
evidence gaps, suggested restrictions and a preliminary recommendation.

Workstream 3 never invents values, never validates its own citations,
and never claims to produce an official NICE decision — see
recommended_prompt_rules in prompts.py.
"""

from .schema import (
    EvidencePacket,
    Asset,
    Precedent,
    RetrievedEvidenceItem,
    RetrievalWarning,
    ReasoningOutput,
    PrecedentComparison,
    Driver,
    EvidenceGap,
    SuggestedRestriction,
    PreliminaryRecommendation,
)
from .agent import ReasoningAgent

__all__ = [
    "EvidencePacket",
    "Asset",
    "Precedent",
    "RetrievedEvidenceItem",
    "RetrievalWarning",
    "ReasoningOutput",
    "PrecedentComparison",
    "Driver",
    "EvidenceGap",
    "SuggestedRestriction",
    "PreliminaryRecommendation",
    "ReasoningAgent",
]
