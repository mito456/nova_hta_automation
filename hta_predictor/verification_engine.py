"""Independent AI verification engine for Milestone 2.5.

Orchestrates tiered Gemini verification of Milestone 2 classifications:

- Tier 1: high-confidence, unflagged documents -> one independent pass.
- Tier 2: lower-confidence / ambiguous documents -> primary + secondary.
- Tier 3: review/conflict/unknown cases -> primary + secondary, judge on
  disagreement.

Consensus rules are deterministic. The judge inspects the source context and
competing interpretations; it never simply picks the majority. Original
classifications are never modified here - this module only produces separate
verification results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .config import (
    GEMINI_JUDGE_MODEL,
    GEMINI_PRIMARY_MODEL,
    GEMINI_SECONDARY_MODEL,
    resolve_judge_model,
    resolve_secondary_model,
)
from .verification_client import GeminiVerifierClient, VerificationConfigError
from .verification_context import (
    VerificationContext,
    build_judge_prompt,
    build_verification_prompt,
)
from .verification_models import (
    CONTROLLED_VOCABULARIES,
    VERIFIED_FIELDS,
    DocumentVerificationSummary,
    FieldVerificationResult,
    GeminiVerificationResponse,
    ModelFieldVerdict,
    VerificationFailure,
)

AGREE = "agree"
DISAGREE = "disagree"
UNCERTAIN = "uncertain"
INSUFFICIENT = "insufficient_evidence"
NOT_APPLICABLE = "not_applicable"
API_FAILURE = "api_failure"
PROBABLE_RULE_ERROR = "probable_rule_error"

_FOLLOWUP_STATUSES = frozenset({DISAGREE, UNCERTAIN, INSUFFICIENT, PROBABLE_RULE_ERROR, API_FAILURE})


def normalise_value(value: Optional[str]) -> Optional[str]:
    """Normalise a metadata value for comparison."""
    if value is None:
        return None
    cleaned = value.strip().lower()
    return cleaned or None


def values_match(a: Optional[str], b: Optional[str]) -> bool:
    return normalise_value(a) == normalise_value(b)


def compare_with_original(
    original_value: Optional[str],
    verdict: ModelFieldVerdict,
) -> str:
    """Deterministically reconcile a model verdict against the original value.

    The model's agree/disagree claim is checked against the values it actually
    returned, so inconsistent responses cannot slip through:

    - claims *agree* but returns a different value        -> disagree
    - claims *disagree* but returns the same value        -> agree
    - claims *disagree* without any replacement value     -> disagree (kept)
    """
    status = verdict.status
    if status in (UNCERTAIN, INSUFFICIENT, NOT_APPLICABLE):
        return status

    returned = verdict.verified_value
    matches_original = values_match(returned, original_value)

    if status == AGREE:
        # An explicit matching value or an explicit confirmation of a null.
        if returned is None and original_value is not None:
            # Agreeing with a non-null original without restating it is fine.
            return AGREE
        return AGREE if matches_original else DISAGREE

    # status == disagree
    if returned is not None and matches_original:
        return AGREE
    return DISAGREE


def vocabulary_ok(field_name: str, value: Optional[str]) -> bool:
    """True when *value* is inside the controlled vocabulary (free-form fields pass)."""
    vocab = CONTROLLED_VOCABULARIES.get(field_name)
    if vocab is None:
        return True
    if value is None:
        return True
    return normalise_value(value) in vocab


def assign_tier(classified: dict, single_model: bool = False) -> int:
    """Assign the verification tier for one classified document."""
    if single_model:
        return 1

    issues = classified.get("classification_issues") or []
    unknown_values = any(
        classified.get(f) == "unknown"
        for f in ("lifecycle_stage", "document_type", "document_role", "version_status")
    )
    ambiguous_mapping = bool(classified.get("appraisal_id")) and not classified.get("asset_name")

    if (
        classified.get("needs_review")
        or classified.get("classification_status") not in (None, "classified")
        or issues
        or unknown_values
        or ambiguous_mapping
    ):
        return 3

    if float(classified.get("classification_confidence") or 0.0) < 0.8:
        return 2
    return 1


def strategy_for_tier(tier: int) -> str:
    return {1: "tier1_single", 2: "tier2_multi", 3: "tier3_multi_judge"}[tier]


@dataclass
class DocumentVerificationOutcome:
    """Everything produced by verifying one document."""

    summary: DocumentVerificationSummary
    field_results: list[FieldVerificationResult] = field(default_factory=list)
    failures: list[VerificationFailure] = field(default_factory=list)


class VerificationEngine:
    """Runs independent Gemini verification over classified documents."""

    def __init__(
        self,
        client: GeminiVerifierClient,
        primary_model: str | None = None,
        secondary_model: str | None = None,
        judge_model: str | None = None,
        single_model: bool = False,
    ) -> None:
        self.client = client
        self.primary_model = primary_model or GEMINI_PRIMARY_MODEL
        self.secondary_model = secondary_model or resolve_secondary_model()
        self.judge_model = judge_model or resolve_judge_model()
        self.single_model = single_model

    # ------------------------------------------------------------------
    # Model calls
    # ------------------------------------------------------------------

    def _call_verifier(
        self,
        model_name: str,
        prompt: str,
        document_id: str,
        stage: str,
    ) -> tuple[Optional[GeminiVerificationResponse], Optional[VerificationFailure]]:
        """Call one verifier model; never raises, returns failure record instead."""
        try:
            response = self.client.generate_json(model_name, prompt)
            return response, None
        except VerificationConfigError as exc:
            raise  # config problems must stop the pipeline loudly
        except Exception as exc:  # noqa: BLE001
            failure = VerificationFailure(
                document_id=document_id,
                field=None,
                failure_type=self.client.failure_type(exc),
                model=model_name,
                attempts=getattr(self.client, "max_retries", 0),
                error=f"{stage}: {type(exc).__name__}: {exc}"[:500],
            )
            return None, failure

    def _normalise_response(
        self,
        response: GeminiVerificationResponse,
        context: VerificationContext,
    ) -> dict[str, ModelFieldVerdict]:
        """Map response entries onto canonical fields with deterministic fixes."""
        by_field: dict[str, ModelFieldVerdict] = {}
        for entry in response.fields:
            name = entry.field.strip().lower()
            if name not in VERIFIED_FIELDS:
                continue  # ignore invented fields
            by_field[name] = entry

        fixed: dict[str, ModelFieldVerdict] = {}
        for name in VERIFIED_FIELDS:
            original = context.classified.get(name)
            entry = by_field.get(name)
            if entry is None:
                # Missing field in an otherwise valid response -> uncertain.
                entry = ModelFieldVerdict(
                    field=name,
                    original_value=original,
                    verified_value=None,
                    status=UNCERTAIN,
                    confidence=0.0,
                    reason="field missing from model response",
                )
            else:
                # Enforce controlled vocabularies: out-of-vocabulary verified
                # values cannot stand; downgrade to uncertain.
                if (
                    entry.status in (AGREE, DISAGREE)
                    and entry.verified_value is not None
                    and not vocabulary_ok(name, entry.verified_value)
                ):
                    entry = entry.model_copy(
                        update={
                            "status": UNCERTAIN,
                            "confidence": min(entry.confidence, 0.5),
                            "reason": (entry.reason + " [out-of-vocabulary value rejected]")[:400],
                        }
                    )
                # Deterministic reconciliation with the original value.
                resolved = compare_with_original(original, entry)
                if resolved != entry.status:
                    entry = entry.model_copy(
                        update={
                            "status": resolved,
                            "reason": (entry.reason + f" [adjusted: {resolved}]")[:400],
                        }
                    )
            fixed[name] = entry
        return fixed

    # ------------------------------------------------------------------
    # Consensus
    # ------------------------------------------------------------------

    def _consensus(
        self,
        original_value: Optional[str],
        verdicts: list[tuple[str, ModelFieldVerdict]],
    ) -> tuple[str, Optional[str], float, list[str]]:
        """Deterministic consensus across models for one field.

        Returns (status, verified_value, confidence, judge_reason_or_empty).
        Status PROBABLE_RULE_ERROR marks multi-model agreement against the
        original rule-based value.
        """
        if len(verdicts) == 1:
            _, v = verdicts[0]
            return v.status, v.verified_value, v.confidence, ""

        statuses = [v.status for _, v in verdicts]

        if all(s == NOT_APPLICABLE for s in statuses):
            return NOT_APPLICABLE, None, max(v.confidence for _, v in verdicts), ""
        if all(s == INSUFFICIENT for s in statuses):
            return INSUFFICIENT, None, max(v.confidence for _, v in verdicts), ""
        if all(s == UNCERTAIN for s in statuses):
            return UNCERTAIN, None, max(v.confidence for _, v in verdicts), ""

        definite = [(m, v) for m, v in verdicts if v.status in (AGREE, DISAGREE)]
        if not definite:
            # Only uncertain / insufficient left: prefer any concrete signal.
            non_na = [(m, v) for m, v in verdicts if v.status != NOT_APPLICABLE]
            pool = non_na or verdicts
            best = max(pool, key=lambda mv: mv[1].confidence)[1]
            return best.status, best.verified_value, best.confidence, ""

        agree_set = {m for m, v in definite if v.status == AGREE}
        disagree_set = {m for m, v in definite if v.status == DISAGREE}

        if agree_set and disagree_set:
            return "judge", None, 0.0, ""
        if disagree_set and not agree_set:
            dissenters = [v for m, v in verdicts if v.status == DISAGREE]
            values = {normalise_value(v.verified_value) for v in dissenters}
            conf = sum(v.confidence for v in dissenters) / len(dissenters)
            if len(disagree_set) > 1 and len(values) > 1:
                # Multi-model disagreement with different replacement values
                return PROBABLE_RULE_ERROR, None, conf, ""
            if len(disagree_set) > 1 and len(values) == 1:
                # Multi-model agreement against original on the same value
                value = next(iter(dissenters)).verified_value
                return DISAGREE, value, conf, ""
            # Single-model disagreement
            value = dissenters[0].verified_value if dissenters else None
            return DISAGREE, value, conf, ""
        # At least one agree, no disagreements: adopt agree using available
        # evidence (covers the "one model uncertain" case).
        supporters = [v for m, v in verdicts if v.status == AGREE]
        conf = sum(v.confidence for v in supporters) / len(supporters)
        value = next((v.verified_value for v in supporters if v.verified_value is not None), None)
        return AGREE, value, conf, ""

    def _build_disputes(
        self,
        context: VerificationContext,
        per_model: dict[str, dict[str, ModelFieldVerdict]],
        disputed_fields: list[str],
    ) -> list[dict]:
        disputes = []
        for name in disputed_fields:
            candidates = []
            for model_name, verdicts in per_model.items():
                v = verdicts.get(name)
                if v is not None:
                    candidates.append(
                        {
                            "model": model_name,
                            "verified_value": v.verified_value,
                            "status": v.status,
                            "reason": v.reason[:200],
                        }
                    )
            disputes.append(
                {
                    "field": name,
                    "original_value": context.classified.get(name),
                    "candidates": candidates,
                }
            )
        return disputes

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def verify_document(self, context: VerificationContext) -> DocumentVerificationOutcome:
        classified = context.classified
        tier = assign_tier(classified, single_model=self.single_model)
        strategy = strategy_for_tier(tier)

        base = {
            "document_id": context.document_id,
            "appraisal_id": classified.get("appraisal_id"),
            "asset_name": classified.get("asset_name"),
        }

        prompt = build_verification_prompt(context)

        # --- primary verifier -------------------------------------------
        primary_response, primary_failure = self._call_verifier(
            self.primary_model, prompt, context.document_id, stage="primary"
        )

        if primary_response is None:
            # Fallback: attempt the secondary model if configured differently.
            fallback_models: list[str] = []
            if self.secondary_model != self.primary_model:
                fallback_models.append(self.secondary_model)

            secondary_response = None
            secondary_failure = None
            for fallback in fallback_models:
                secondary_response, secondary_failure = self._call_verifier(
                    fallback, prompt, context.document_id, stage="secondary_fallback"
                )
                if secondary_response is not None:
                    break

            if secondary_response is None:
                failures = [f for f in (primary_failure, secondary_failure) if f is not None]
                return self._api_failure_outcome(context, tier, strategy, failures)

            verdicts = self._normalise_response(secondary_response, context)
            models_used = [self.secondary_model]
            per_model = {self.secondary_model: verdicts}
            planned_strategy = strategy + "_fallback"
        else:
            verdicts = self._normalise_response(primary_response, context)
            models_used = [self.primary_model]
            per_model = {self.primary_model: verdicts}
            planned_strategy = strategy

        # --- secondary verifier (tiers 2/3) ------------------------------
        pending_failures: list[VerificationFailure] = []
        if tier >= 2 and not self.single_model and self.secondary_model != self.primary_model \
                and primary_response is not None:
            secondary_response, secondary_failure = self._call_verifier(
                self.secondary_model, prompt, context.document_id, stage="secondary"
            )
            if secondary_response is not None:
                second_verdicts = self._normalise_response(secondary_response, context)
                per_model[self.secondary_model] = second_verdicts
                models_used.append(self.secondary_model)
            elif secondary_failure is not None:
                # Continue with primary-only evidence; record the failure.
                pending_failures.append(secondary_failure)

        # --- per-field consensus -----------------------------------------
        field_results: list[FieldVerificationResult] = []

        consensus_by_field: dict[str, tuple[str, Optional[str], float, str]] = {}
        disputed_fields: list[str] = []
        for name in VERIFIED_FIELDS:
            contributions = [
                (model_name, verdicts[name]) for model_name, verdicts in per_model.items()
            ]
            status, value, confidence, judge_note = self._consensus(
                classified.get(name), contributions
            )
            consensus_by_field[name] = (status, value, confidence, judge_note)
            if status == "judge":
                disputed_fields.append(name)

        # --- judge pass ---------------------------------------------------
        if disputed_fields:
            judge_model = self.judge_model
            disputes = self._build_disputes(context, per_model, disputed_fields)
            judge_prompt = build_judge_prompt(context, disputes)
            judge_response, judge_failure = self._call_verifier(
                judge_model, judge_prompt, context.document_id, stage="judge"
            )
            if judge_failure is not None:
                pending_failures.append(judge_failure)
            if judge_response is not None and judge_model not in models_used:
                models_used.append(judge_model)

            judged = {}
            if judge_response is not None:
                judged = self._normalise_response(judge_response, context)

            for name in disputed_fields:
                if name in judged:
                    jv = judged[name]
                    consensus_by_field[name] = (jv.status, jv.verified_value, jv.confidence, "")
                else:
                    # Judge failed for this field: keep unresolved, flag followup.
                    prior = consensus_by_field[name]
                    consensus_by_field[name] = (UNCERTAIN, None, min(prior[2], 0.5),
                                                "judge unavailable")

        # --- assemble results ---------------------------------------------
        for name in VERIFIED_FIELDS:
            status, value, confidence, judge_note = consensus_by_field[name]
            reasons: list[str] = []
            signals: list[str] = []
            for model_name, verdict_map in per_model.items():
                v = verdict_map.get(name)
                if v is None:
                    continue
                if v.reason:
                    reasons.append(f"[{model_name}] {v.reason[:250]}")
                if v.source_signal:
                    signals.append(v.source_signal)
            if judge_note:
                reasons.append(judge_note)
            if not signals:
                signals = context.source_signals[:3]

            final_status = status
            field_results.append(
                FieldVerificationResult(
                    **base,
                    field=name,
                    original_value=classified.get(name),
                    verified_value=value,
                    verification_status=final_status,
                    verification_confidence=round(float(confidence), 4),
                    verification_strategy=planned_strategy,
                    models_used=models_used,
                    reason=" | ".join(reasons)[:800],
                    source_signals=signals,
                    needs_followup=final_status in _FOLLOWUP_STATUSES,
                )
            )

        summary = self._summarise(context, tier, planned_strategy, field_results)
        return DocumentVerificationOutcome(
            summary=summary,
            field_results=field_results,
            failures=pending_failures,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _api_failure_outcome(
        self,
        context: VerificationContext,
        tier: int,
        strategy: str,
        failures: list[VerificationFailure],
    ) -> DocumentVerificationOutcome:
        classified = context.classified
        field_results = []
        for name in VERIFIED_FIELDS:
            field_results.append(
                FieldVerificationResult(
                    document_id=context.document_id,
                    appraisal_id=classified.get("appraisal_id"),
                    asset_name=classified.get("asset_name"),
                    field=name,
                    original_value=classified.get(name),
                    verified_value=None,
                    verification_status=API_FAILURE,
                    verification_confidence=0.0,
                    verification_strategy=strategy,
                    models_used=[],
                    reason="all Gemini verification calls failed",
                    source_signals=[],
                    needs_followup=True,
                )
            )
        summary = self._summarise(context, tier, strategy, field_results)
        return DocumentVerificationOutcome(
            summary=summary, field_results=field_results, failures=failures
        )

    @staticmethod
    def _summarise(
        context: VerificationContext,
        tier: int,
        strategy: str,
        field_results: list[FieldVerificationResult],
    ) -> DocumentVerificationSummary:
        counts = DocumentVerificationSummary(
            document_id=context.document_id,
            appraisal_id=context.classified.get("appraisal_id"),
            asset_name=context.classified.get("asset_name"),
            strategy=strategy,
            tier=tier,
            fields_verified=len(field_results),
        )
        for r in field_results:
            attr = {
                AGREE: "agree_count",
                DISAGREE: "disagree_count",
                UNCERTAIN: "uncertain_count",
                INSUFFICIENT: "insufficient_evidence_count",
                NOT_APPLICABLE: "not_applicable_count",
                API_FAILURE: "api_failure_count",
                PROBABLE_RULE_ERROR: "probable_rule_error_count",
            }.get(r.verification_status)
            if attr:
                setattr(counts, attr, getattr(counts, attr) + 1)
            if r.needs_followup:
                counts.needs_followup = True
        return counts
