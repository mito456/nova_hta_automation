#!/usr/bin/env python
"""Gemini-independent verification of Milestone 2 classification.

Uses google-genai (latest) with gemini-3.6-flash for independent verification.
Logs timing, errors, and results to terminal.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from google import genai
from google.genai import types

API_KEY = os.getenv("GEMINI_API_KEY")
PRIMARY_MODEL = "gemini-3.6-flash"
FALLBACK_MODEL = "gemini-3.5-flash"
TIMEOUT_SECONDS = 60
MAX_RETRIES = 2

client = genai.Client(api_key=API_KEY)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def log(msg: str, level: str = "INFO"):
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Gemini call with retries + fallback
# ---------------------------------------------------------------------------
def call_gemini(prompt: str, model: str = PRIMARY_MODEL, temperature: float = 0.1) -> str | None:
    """Call Gemini with retries and model fallback. Returns raw text or None."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            t0 = time.monotonic()
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=2048,
                ),
            )
            elapsed = time.monotonic() - t0
            text = response.text
            if not text or not text.strip():
                log(f"  Empty response from {model} (attempt {attempt})", "WARN")
                continue
            log(f"  Gemini {model} responded in {elapsed:.1f}s ({len(text)} chars)")
            return text.strip()
        except Exception as e:
            elapsed = time.monotonic() - t0
            log(f"  Gemini {model} error (attempt {attempt}): {type(e).__name__}: {e} [{elapsed:.1f}s]", "ERROR")
            if attempt < MAX_RETRIES:
                time.sleep(1.5 * attempt)

    # Fallback to alternate model
    if model == PRIMARY_MODEL:
        log(f"  Falling back to {FALLBACK_MODEL}", "WARN")
        return call_gemini(prompt, model=FALLBACK_MODEL, temperature=temperature)

    return None


def parse_json_from_response(text: str) -> dict | None:
    """Extract JSON from Gemini response, handling markdown fences."""
    cleaned = text.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0]
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0]
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        log(f"  JSON parse error: {e}", "ERROR")
        log(f"  Raw text (first 300): {cleaned[:300]}", "DEBUG")
        return None


# ---------------------------------------------------------------------------
# Verification prompt
# ---------------------------------------------------------------------------
VERIFY_PROMPT = """You are an independent document classifier for NICE Health Technology Assessment documents.

Given the extracted text from the first few pages of a NICE document, classify it.

DIMENSIONS (use ONLY these exact values):
1. lifecycle_stage: published | in_development | awaiting_development | topic_prioritisation | guideline | health_technology_guidance | rules | unknown
2. document_type: final_guidance | draft_guidance | information_for_public | committee_papers | final_appraisal_determination | appraisal_consultation_document | final_scope | draft_scope | stakeholder_comments | equality_impact_assessment | resource_impact | implementation_support | project_information | company_submission | evidence_review | research | statistical_data | methodology_rules | administrative | other | unknown
3. document_role: primary_decision | primary_evidence | supporting_evidence | background | administrative | unknown
4. version_status: final | draft | consultation | historical | current | unknown
5. confidentiality: public | non_confidential | confidential | unknown
6. relevance: high | medium | low | exclude | unknown
7. appraisal_id: extract if present (TA*, HTG*, ID*, GID-TA*, TSID*), or null
8. asset_name: drug/technology name if identifiable, or null

RULES:
- Base classification ONLY on document content text below.
- Do NOT use folder path or filename.
- Be precise with the exact vocabulary values above.

Respond ONLY with JSON:
{
  "lifecycle_stage": "...",
  "document_type": "...",
  "document_role": "...",
  "version_status": "...",
  "confidentiality": "...",
  "relevance": "...",
  "appraisal_id": "...",
  "asset_name": "...",
  "reasoning": "brief explanation of key signals"
}

Document text:
"""


# ---------------------------------------------------------------------------
# Main verification
# ---------------------------------------------------------------------------
def main():
    log("=" * 70)
    log("MILESTONE 2 - GEMINI INDEPENDENT VERIFICATION")
    log(f"Model: {PRIMARY_MODEL} (fallback: {FALLBACK_MODEL})")
    log(f"Timeout: {TIMEOUT_SECONDS}s, Retries: {MAX_RETRIES}")
    log("=" * 70)

    # Load data
    with open(os.path.join(DATA_DIR, "pages.jsonl"), encoding="utf-8") as f:
        pages = [json.loads(line) for line in f if line.strip()]
    log(f"Loaded {len(pages)} pages")

    with open(os.path.join(DATA_DIR, "documents.jsonl"), encoding="utf-8") as f:
        docs_by_id = {d["document_id"]: d for d in (json.loads(line) for line in f if line.strip())}
    log(f"Loaded {len(docs_by_id)} documents")

    with open(os.path.join(DATA_DIR, "classified_documents.jsonl"), encoding="utf-8") as f:
        classified_by_id = {d["document_id"]: d for d in (json.loads(line) for line in f if line.strip())}
    log(f"Loaded {len(classified_by_id)} classified documents")

    # Target documents covering all required categories
    targets = [
        # Published appraisal - final guidance
        ("TA664_published_final", "Technology appraisal guidance/Published/Liraglutide (TA664)/Guidance/liraglutide-for-managing-overweight-and-obesity-pdf-82609259121349.pdf"),
        ("TA875_published_final", "Technology appraisal guidance/Published/Semaglutide (TA875)/Guidance/semaglutide-for-managing-overweight-and-obesity-pdf-82613674831813.pdf"),
        # Published appraisal - draft guidance (conflict)
        ("TA664_draft_conflict", "Technology appraisal guidance/Published/Liraglutide (TA664)/History/Draft guidance/1.pdf"),
        # In Development - project info
        ("ID6516_indev_projinfo", "Technology appraisal guidance/In Development/Orforglipron (ID6516)/Project information/34209-Orforglipron-for-Obesity-V1.0-AUG2024-NON-CONF.pdf"),
        # Awaiting Development
        ("ID6706_awaiting", "Technology appraisal guidance/Awaiting Development/Orforglipron sleep apnoea (ID6706)/39684-Orforglipron-for-Obstructive-Sleep-Apnoea-with-Obesity-or-Overweight-V1.0-OCT2025-NON-CONF.pdf"),
        # Health Technology Guidance
        ("HTG293_htg_final", "HeathTech guidance/Laparoscopic gastric plication (HTG293)/Guidance/laparoscopic-gastric-plication-for-the-treatment-of-severe-obesity-pdf-1809590180058565.pdf"),
        # NICE guideline (no appraisal ID)
        ("NG246_guideline", "NICE guidelines/Overweight and obesity management/Guidance/overweight-and-obesity-management-pdf-66143959958725.pdf"),
        # Committee papers
        ("TA664_committee", "Technology appraisal guidance/Published/Liraglutide (TA664)/History/Draft guidance/committee-papers-2.pdf"),
    ]

    results = []
    total_start = time.monotonic()

    for label, path in targets:
        log(f"\n--- Verifying: {label} ---")

        # Find doc ID
        doc_id = None
        for did, doc in docs_by_id.items():
            if doc["relative_path"] == path:
                doc_id = did
                break
        if not doc_id:
            log(f"  SKIP: path not found in documents.jsonl", "WARN")
            continue

        doc = docs_by_id[doc_id]
        cls = classified_by_id.get(doc_id, {})
        log(f"  File: {doc['filename']}")
        log(f"  Rule classification: lifecycle={cls.get('lifecycle_stage')}, type={cls.get('document_type')}, role={cls.get('document_role')}, version={cls.get('version_status')}, conf={cls.get('confidentiality')}, rel={cls.get('relevance')}")

        # Get first 3 pages
        doc_pages = sorted(
            [p for p in pages if p["document_id"] == doc_id],
            key=lambda x: x["page_number"],
        )[:3]

        if not doc_pages:
            log(f"  SKIP: no pages found", "WARN")
            continue

        text = "\n\n".join(
            f'--- Page {p["page_number"]} ---\n{p["text"][:1500]}'
            for p in doc_pages
        )

        prompt = VERIFY_PROMPT + text[:4000]
        log(f"  Sending {len(prompt)} chars to Gemini...")

        t0 = time.monotonic()
        raw = call_gemini(prompt)
        elapsed = time.monotonic() - t0

        if raw is None:
            log(f"  FAILED: Gemini returned no response after all retries", "ERROR")
            results.append({
                "label": label,
                "doc_id": doc_id,
                "status": "api_failure",
                "rule_values": cls,
                "elapsed_seconds": round(elapsed, 1),
            })
            continue

        gemini_result = parse_json_from_response(raw)
        if gemini_result is None:
            log(f"  FAILED: Could not parse Gemini response", "ERROR")
            results.append({
                "label": label,
                "doc_id": doc_id,
                "status": "parse_failure",
                "rule_values": cls,
                "gemini_raw": raw[:500],
                "elapsed_seconds": round(elapsed, 1),
            })
            continue

        # Compare fields
        fields = ["lifecycle_stage", "document_type", "document_role", "version_status", "confidentiality", "relevance"]
        match_details = {}
        for f in fields:
            rule_val = cls.get(f, "unknown")
            gem_val = gemini_result.get(f, "unknown")
            match_details[f] = {
                "rule": rule_val,
                "gemini": gem_val,
                "match": rule_val == gem_val,
            }

        match_count = sum(1 for v in match_details.values() if v["match"])
        total_fields = len(fields)

        # Log field-by-field comparison
        for f, detail in match_details.items():
            status = "OK" if detail["match"] else "DIFF"
            log(f"  {status} {f}: rule={detail['rule']} | gemini={detail['gemini']}")

        aid_match = cls.get("appraisal_id") == gemini_result.get("appraisal_id")
        an_match = cls.get("asset_name") == gemini_result.get("asset_name")
        log(f"  {'OK' if aid_match else 'DIFF'} appraisal_id: rule={cls.get('appraisal_id')} | gemini={gemini_result.get('appraisal_id')}")
        log(f"  {'OK' if an_match else 'DIFF'} asset_name: rule={cls.get('asset_name')} | gemini={gemini_result.get('asset_name')}")
        log(f"  Match rate: {match_count}/{total_fields} fields | Gemini reasoning: {gemini_result.get('reasoning', '')[:150]}")

        results.append({
            "label": label,
            "doc_id": doc_id,
            "status": "verified",
            "rule_values": {f: cls.get(f) for f in fields + ["appraisal_id", "asset_name"]},
            "gemini_values": {f: gemini_result.get(f) for f in fields + ["appraisal_id", "asset_name"]},
            "match_details": match_details,
            "field_agreement": f"{match_count}/{total_fields}",
            "appraisal_id_match": aid_match,
            "asset_name_match": an_match,
            "gemini_reasoning": gemini_result.get("reasoning", ""),
            "elapsed_seconds": round(elapsed, 1),
        })

        time.sleep(0.5)  # Rate limiting

    total_elapsed = time.monotonic() - total_start

    # Summary
    log("\n" + "=" * 70)
    log("VERIFICATION SUMMARY")
    log("=" * 70)

    verified = [r for r in results if r.get("status") == "verified"]
    failed = [r for r in results if r.get("status") != "verified"]

    log(f"Documents verified: {len(verified)}/{len(results)}")
    log(f"API/parse failures: {len(failed)}")
    log(f"Total time: {total_elapsed:.1f}s")

    total_fields = 0
    matched_fields = 0
    for r in verified:
        for f, detail in r.get("match_details", {}).items():
            total_fields += 1
            if detail["match"]:
                matched_fields += 1

    if total_fields > 0:
        log(f"Overall field agreement: {matched_fields}/{total_fields} ({100*matched_fields/total_fields:.1f}%)")

    # Field-level breakdown
    if verified:
        log("\nField-level agreement:")
        for field in ["lifecycle_stage", "document_type", "document_role", "version_status", "confidentiality", "relevance"]:
            field_matches = sum(1 for r in verified if r.get("match_details", {}).get(field, {}).get("match", False))
            log(f"  {field}: {field_matches}/{len(verified)} ({100*field_matches/len(verified):.0f}%)")

    # Agreement rate
    aid_matches = sum(1 for r in verified if r.get("appraisal_id_match", False))
    an_matches = sum(1 for r in verified if r.get("asset_name_match", False))
    log(f"  appraisal_id: {aid_matches}/{len(verified)} ({100*aid_matches/len(verified):.0f}%)")
    log(f"  asset_name: {an_matches}/{len(verified)} ({100*an_matches/len(verified):.0f}%)")

    # Save results
    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": PRIMARY_MODEL,
        "fallback_model": FALLBACK_MODEL,
        "documents_sampled": len(results),
        "documents_verified": len(verified),
        "total_fields_compared": total_fields,
        "fields_agreed": matched_fields,
        "agreement_rate": round(100 * matched_fields / total_fields, 1) if total_fields > 0 else 0,
        "field_level_agreement": {},
        "results": results,
    }
    for field in ["lifecycle_stage", "document_type", "document_role", "version_status", "confidentiality", "relevance", "appraisal_id", "asset_name"]:
        if field in ("appraisal_id", "asset_name"):
            matches = sum(1 for r in verified if r.get(f"{field}_match", False))
        else:
            matches = sum(1 for r in verified if r.get("match_details", {}).get(field, {}).get("match", False))
        output["field_level_agreement"][field] = {"agreed": matches, "total": len(verified), "rate": round(100 * matches / len(verified), 1) if verified else 0}

    out_path = os.path.join(DATA_DIR, "gemini_verification_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    log(f"\nResults saved to: {out_path}")

    return 0 if matched_fields == total_fields else 1


if __name__ == "__main__":
    raise SystemExit(main())
