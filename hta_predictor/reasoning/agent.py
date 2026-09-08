"""
ReasoningAgent — the public entry point for Workstream 3.

    packet = EvidencePacket.model_validate(evidence_packet_json)
    agent = ReasoningAgent()                 # reads GEMINI_API_KEY from env
    output = agent.run(packet)               # -> ReasoningOutput

Pipeline (per report section 7):

    EvidencePacket -> precedent_comparison (deterministic)
                   -> prompt construction
                   -> Gemini JSON-mode reasoning
                   -> json.loads + LLMReasoningPayload.model_validate(...)
                   -> ReasoningOutput
"""

from __future__ import annotations

from typing import Optional

from .calibration import apply_outcome_calibration
from .llm_agent import GeminiReasoningClient, LLMReasoningPayload
from .mock import mock_reasoning_payload
from .output_normalisation import normalise_reasoning_output
from .precedent import build_precedent_comparison
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .schema import EvidencePacket, ReasoningOutput


class ReasoningAgent:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        use_mock: bool = False,
    ):
        """
        api_key / model: forwarded to GeminiReasoningClient. Ignored if
            use_mock=True.
        use_mock: skip the network call and generate a deterministic,
            rule-based LLMReasoningPayload instead — for local testing
            or environments without a GEMINI_API_KEY.
        """
        self.use_mock = use_mock
        self._client: Optional[GeminiReasoningClient] = None
        self._model_name = model
        if not use_mock:
            self._client = GeminiReasoningClient(api_key=api_key, model=model)
            self._model_name = self._client.model

    def run(self, packet: EvidencePacket) -> ReasoningOutput:
        # Deterministic layer: pick + summarise the closest precedent in code.
        # This is authoritative and is never sent back through / overwritten by
        # the LLM (it is not part of LLMReasoningPayload).
        precedent_comparison = build_precedent_comparison(packet)

        fallback_used = False
        fallback_reason: Optional[str] = None
        if self.use_mock:
            llm_payload: LLMReasoningPayload = mock_reasoning_payload(packet, precedent_comparison)
            model_used = "mock"
            provider = "mock"
        else:
            user_prompt = build_user_prompt(packet, precedent_comparison)
            llm_payload = self._client.generate(SYSTEM_PROMPT, user_prompt)
            # Report the model that actually produced the output — may be a
            # fallback further down the chain than the primary.
            model_used = getattr(self._client, "last_model_used", None) or self._model_name
            provider = "gemini"
            inner = getattr(self._client, "_client", None)
            fallback_used = bool(getattr(inner, "fell_back", False))
            fallback_reason = getattr(inner, "fallback_reason", "") or None

        # Assemble the two layers side by side. `precedent_comparison` is the
        # deterministic decision context; the remaining fields are the LLM's
        # independent preliminary review. The LLM's
        # `preliminary_recommendation.category` may legitimately differ from the
        # closest precedent's historical recommendation class — that divergence
        # is preserved here, not reconciled, and `preliminary_recommendation`
        # carries a disclaimer that it is not an official decision.
        assembled = ReasoningOutput(
            request_id=packet.request_id,
            precedent_comparison=precedent_comparison,
            positive_drivers=llm_payload.positive_drivers,
            negative_drivers=llm_payload.negative_drivers,
            evidence_gaps=llm_payload.evidence_gaps,
            suggested_restrictions=llm_payload.suggested_restrictions,
            preliminary_recommendation=llm_payload.preliminary_recommendation,
            reasoning_narrative=llm_payload.reasoning_narrative,
            domain_assessment=getattr(llm_payload, "domain_assessment", None),
            decision_rationale=getattr(llm_payload, "decision_rationale", None),
            model_used=model_used,
            reasoning_provider=provider,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
        )
        # Output normalisation runs for BOTH the mock and live paths, before
        # verification, so WS4 and the UI always see de-duplicated, provenance-
        # preserving output (NOVA hardening FIX 2.3 / 2.5). The calibration guard
        # then enforces WS3's own outcome-vs-domain-assessment consistency
        # (NOVA WS3 PART 2 / 3) — still WS3, never WS4's job.
        normalised = normalise_reasoning_output(assembled, packet)
        return apply_outcome_calibration(normalised, enable_remap=not self.use_mock)
