"""
ReasoningAgent — the public entry point for Workstream 3.

    packet = EvidencePacket.model_validate(evidence_packet_json)
    agent = ReasoningAgent()                 # reads XAI_API_KEY from env
    output = agent.run(packet)               # -> ReasoningOutput

Pipeline (per report section 7):

    EvidencePacket -> precedent_comparison (deterministic)
                   -> prompt construction
                   -> Grok structured reasoning (tool-use)
                   -> Pydantic validation
                   -> ReasoningOutput
"""

from __future__ import annotations

from typing import Optional

from .llm_agent import GrokReasoningClient, LLMReasoningPayload
from .mock import mock_reasoning_payload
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
        api_key / model: forwarded to GrokReasoningClient. Ignored if
            use_mock=True.
        use_mock: skip the network call and generate a deterministic,
            rule-based LLMReasoningPayload instead — for local testing
            or environments without an XAI_API_KEY.
        """
        self.use_mock = use_mock
        self._client: Optional[GrokReasoningClient] = None
        self._model_name = model
        if not use_mock:
            self._client = GrokReasoningClient(api_key=api_key, model=model)
            self._model_name = self._client.model

    def run(self, packet: EvidencePacket) -> ReasoningOutput:
        precedent_comparison = build_precedent_comparison(packet)

        if self.use_mock:
            llm_payload: LLMReasoningPayload = mock_reasoning_payload(packet, precedent_comparison)
            model_used = "mock"
        else:
            user_prompt = build_user_prompt(packet, precedent_comparison)
            llm_payload = self._client.generate(SYSTEM_PROMPT, user_prompt)
            model_used = self._model_name

        return ReasoningOutput(
            request_id=packet.request_id,
            precedent_comparison=precedent_comparison,
            positive_drivers=llm_payload.positive_drivers,
            negative_drivers=llm_payload.negative_drivers,
            evidence_gaps=llm_payload.evidence_gaps,
            suggested_restrictions=llm_payload.suggested_restrictions,
            preliminary_recommendation=llm_payload.preliminary_recommendation,
            reasoning_narrative=llm_payload.reasoning_narrative,
            model_used=model_used,
        )
