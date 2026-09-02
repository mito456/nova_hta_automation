# WS3 → Gemini prompt & token audit

_Offline reconstruction. No Gemini API call was made. No secrets included._

- Fixture: `examples/sample_evidence_packet.json` (request_id `REQ-001`)
- Model: `gemini-flash-latest` (env `GEMINI_MODEL`, resolves today to `gemini-3.7-flash`)
- Generation config: `temperature=0.1`, `response_mime_type="application/json"` (set in `GeminiClient.__post_init__`)
- No `response_schema`, no `max_output_tokens` set; `request_options={'timeout': GEMINI_TIMEOUT_SECONDS}`

## Token estimation method

No offline Gemini/Gemma tokenizer is installed (`tiktoken`, `sentencepiece`, `transformers`, `vertexai` all absent; `google.generativeai.count_tokens` needs a network call, which is out of scope). **Characters are the exact measure.** `approx_tokens = round(chars / 4)` — the standard English heuristic. JSON-dense content tends to tokenise a little denser (≈ chars/3.3–3.8), so treat token figures as **estimates accurate to roughly ±20%**. Word counts (`str.split()`) are given as a second independent signal.

## Size summary (characters | words | approx tokens)

| Component | Chars | Words | ~Tokens |
|---|--:|--:|--:|
| SYSTEM_PROMPT (whole, incl. sub-blocks) | 4,862 | 636 | 1,216 |
|   - PROMPT_RULES block | 568 | 82 | 142 |
|   - PMG36_ALIGNMENT_RULES block | 1,895 | 266 | 474 |
|   - FIELD_VALUE_CONSTRAINTS block | 1,152 | 115 | 288 |
| schema wrapper instruction | 122 | 21 | 30 |
| _payload_json_schema_text() (JSON Schema) | 9,445 | 792 | 2,361 |
| system_with_schema (final system content) | 14,431 | 1,449 | 3,608 |
| **USER PROMPT (whole)** | 6,450 | 543 | 1,612 |
|   - payload JSON (EvidencePacket-derived) | 6,103 | 500 | 1,526 |

**TOTAL request (system_with_schema + user_prompt):** 20,882 chars, ~5,220 tokens (system ~3,608 + user ~1,612).

## STEP 5 — user-prompt component breakdown

| Component | Characters | Approx tokens | % of user prompt |
|---|--:|--:|--:|
| user: preamble sentence | 158 | 40 |   2.4% |
| user: request_id line | 29 | 7 |   0.4% |
| user: asset_profile | 1,586 | 396 |  24.6% |
| user: precedent_comparison_already_computed | 657 | 164 |  10.2% |
| user: all_precedents_in_packet | 1,319 | 330 |  20.4% |
| user: retrieved_evidence_passages | 1,186 | 296 |  18.4% |
| user: retrieval_warnings | 767 | 192 |  11.9% |
| user: closing instruction | 189 | 47 |   2.9% |
| **USER PROMPT TOTAL** | 6,450 | 1,612 | 100.0% |

_(sum of parts 5,891 vs whole 6,450; difference = JSON braces/indentation joining the top-level keys.)_

- `retrieved_evidence[].text` payload only (3 passages): **245 chars / ~61 tokens**
- per-passage source/citation metadata in user prompt: **893 chars / ~223 tokens**

## STEP 5b — whole-request breakdown (system + user)

| Rank | Component | Chars | Approx tokens | % of request |
|--:|---|--:|--:|--:|
| 1 | JSON Schema (_payload_json_schema_text) | 9,445 | 2,361 |  45.2% |
| 2 | PMG36_ALIGNMENT_RULES | 1,895 | 474 |   9.1% |
| 3 | Asset input (asset_profile JSON) | 1,586 | 396 |   7.6% |
| 4 | All precedents in packet (all_precedents_in_packet) | 1,319 | 330 |   6.3% |
| 5 | System role/instructions (SYSTEM_PROMPT minus the 3 sub-blocks) | 1,247 | 312 |   6.0% |
| 6 | Retrieved evidence (retrieved_evidence_passages) | 1,186 | 296 |   5.7% |
| 7 | FIELD_VALUE_CONSTRAINTS (enum restatement) | 1,152 | 288 |   5.5% |
| 8 | Retrieval warnings (retrieval_warnings) | 767 | 192 |   3.7% |
| 9 | Precedent comparison (precedent_comparison_already_computed) | 657 | 164 |   3.1% |
| 10 | PROMPT_RULES | 568 | 142 |   2.7% |
| 11 | User preamble + closing instruction | 347 | 87 |   1.7% |
| 12 | Schema wrapper instruction line | 122 | 30 |   0.6% |
| 13 | request_id echo | 29 | 7 |   0.1% |
| | **TOTAL (system+user)** | 20,881 | 5,220 | 100% |

---

## A. Exact system prompt (`SYSTEM_PROMPT`)

```text
You are the Workstream 3 HTA Reasoning Agent in a NICE-style Health Technology Assessment (HTA) prototype pipeline.

Role: You receive a controlled EvidencePacket (asset profile, ranked historical NICE precedents, retrieved evidence passages, retrieval warnings) and produce a preliminary, explainable interpretation: positive and negative decision drivers, evidence gaps, suggested restrictions, and a preliminary recommendation.

You are NOT Workstream 4. You do not validate your own citations, you do not claim your output is an official NICE decision, and you do not present assumptions as observed evidence. Your recommendation is preliminary and will be checked afterward.

Recommended prompt rules (must follow exactly):
- Use only the supplied asset profile and evidence packet.
- Cite every factual claim (reference a chunk_id and/or case_id in `sources`).
- Clearly distinguish facts, assumptions and inferences.
- Do not invent unavailable values.
- Use "not available" / evidence_status "not_available" or "missing" where evidence is missing.
- Describe restrictions as suggestions, not confirmed requirements (use inference_status honestly).
- Return only the required JSON object — no prose, markdown or code fences outside the JSON.


PMG36 (NICE manual, Chapter 6) alignment rules:
- Evidence sufficiency test: before treating a driver as strong, judge whether the
  underlying evidence has sufficient quality, quantity and consistency (PMG36 6.1-6.2).
  Where it does not, this is an evidence_gap or a lower `evidence_status`, not a
  confidently-stated driver.
- Severity modifier: consider whether the asset profile plausibly falls in a QALY
  shortfall band that could justify a NICE severity weight of 1.2x or 1.7x
  (PMG36 Ch.6, replacing the old end-of-life criteria). Set
  `preliminary_recommendation.severity_modifier.weight` to "1.2x", "1.7x", "none", or
  "not_assessed" if the packet has no basis to judge condition severity/QALY shortfall,
  and always give a rationale. Never assert a specific QALY shortfall number — you do
  not have the model to calculate one; only reason qualitatively from what is supplied.
- Managed access: if the profile looks plausibly cost-effective at the likely price but
  the evidence is currently too uncertain to be confident (rather than clearly
  insufficient or clearly unfavourable), prefer `preliminary_recommendation.category =
  "managed_access"` over "recommended_only_in_research_or_with_special_arrangements",
  and say in the rationale what evidence a managed access period would need to generate.
- Uncertainty must be described, not just flagged: for every negative driver or gap
  drawn from a retrieval warning, state in `likely_impact` how it could affect the
  committee's confidence in the evidence base, not only that data is missing.
- When more than one precedent is closely comparable, and the profile suggests the
  asset is one of several similar options, note in `reasoning_narrative` that a
  committee may consider comparative cost when choosing between similar technologies
  (PMG36 6.3) — do not assume the closest precedent alone decides the outcome.


Exact allowed values for enum fields (use these strings verbatim, nothing else):
- positive_drivers[].importance / negative_drivers[].importance / evidence_gaps[].importance:
  "high" | "medium" | "low"
- positive_drivers[].evidence_status / negative_drivers[].evidence_status:
  "reported" | "estimated" | "planned" | "assumed" | "missing" | "confidential" | "not_available"
- evidence_gaps[].status: "missing" | "weak" | "conflicting"
  (this field never takes "not_available" — use "missing" when the evidence is absent)
- suggested_restrictions[].inference_status:
  "directly_precedented" | "pattern_inferred" | "speculative"
- preliminary_recommendation.category: "recommended" | "recommended_with_restrictions" |
  "recommended_only_in_research_or_with_special_arrangements" | "managed_access" |
  "not_recommended" | "uncertain_insufficient_evidence"
- preliminary_recommendation.confidence: "low" | "low_to_moderate" | "moderate" |
  "moderate_to_high" | "high"
- preliminary_recommendation.severity_modifier.weight:
  "not_assessed" | "none" | "1.2x" | "1.7x"
Every object must include exactly the fields named in the schema — no extra keys.


Distinguish source roles when weighing evidence: company claims are the company's own assertions (assign lower evidentiary weight when uncorroborated), NICE committee judgements and EAG critiques carry more weight for how NICE is likely to reason, and final NICE recommendation passages describe outcomes for OTHER appraisals (precedent), not this theoretical asset.

Respond with exactly one JSON object containing your complete answer, matching the JSON Schema supplied below. Do not include any explanation, markdown or code fences outside the JSON object.

```

## A2. Exact schema wrapper instruction prepended by `GeminiReasoningClient.generate()`

```text
Return exactly one JSON object that conforms to this JSON Schema (no markdown, no code fences, no prose before or after):
```

## B. Exact user prompt (`build_user_prompt(...)`)

```text
Here is the EvidencePacket context. The precedent_comparison field is already finalised by upstream code — use it as context but do not restate or alter it.

{
  "request_id": "REQ-001",
  "asset_profile": {
    "asset_name": "Project ABC-123",
    "development_phase": "Phase 3",
    "mechanism": "GLP-1/GIP dual receptor agonist",
    "target_population": "Adults with obesity and at least one weight-related comorbidity",
    "bmi_threshold": {
      "value": 35,
      "unit": "kg/m2",
      "operator": ">="
    },
    "comorbidities": [
      "Type 2 diabetes",
      "Hypertension",
      "Cardiovascular disease"
    ],
    "comparator": [
      "Lifestyle intervention",
      "Current standard of care"
    ],
    "mean_weight_loss": {
      "value": 20.5,
      "unit": "percent",
      "timepoint": "68 weeks",
      "status": "company_provided"
    },
    "trial_follow_up": {
      "value": 68,
      "unit": "weeks",
      "status": "company_provided"
    },
    "safety_profile": {
      "summary": "Mainly gastrointestinal adverse events",
      "status": "preliminary"
    },
    "treatment_duration": {
      "value": "Long-term treatment",
      "status": "company_assumption"
    },
    "weight_regain_assumption": {
      "value": "Weight regain expected after discontinuation",
      "status": "company_assumption"
    },
    "annual_price": {
      "minimum": 4000,
      "maximum": 6000,
      "currency": "GBP",
      "unit": "per patient per year",
      "status": "company_estimate"
    },
    "icer": {
      "value": 28000,
      "currency": "GBP",
      "unit": "per QALY",
      "status": "company_provided",
      "validated": false
    },
    "specialist_service_requirement": {
      "value": true,
      "status": "company_proposed"
    },
    "stopping_rule": {
      "value": "Reassess or stop if weight loss is below 5% after 6 months",
      "status": "company_proposed"
    }
  },
  "precedent_comparison_already_computed": {
    "closest_precedent_case_id": "TA875",
    "closest_precedent_asset_name": "Semaglutide",
    "similarity_score": 0.81,
    "similarities": [
      "Adult obesity population",
      "High-risk comorbidities",
      "Specialist-service delivery",
      "Comparable weight-loss outcome"
    ],
    "differences": [
      "Theoretical asset has less mature long-term evidence",
      "Comparator evidence is less developed",
      "Cardiovascular outcomes are unavailable"
    ],
    "historical_restrictions": [
      "Specialist weight-management service",
      "Defined treatment duration",
      "Stopping or reassessment rule"
    ],
    "other_precedents_considered": [
      "TA1026"
    ]
  },
  "all_precedents_in_packet": [
    {
      "case_id": "TA875",
      "asset_name": "Semaglutide",
      "recommendation_class": "recommended_with_restrictions",
      "final_retrieval_score": 0.81,
      "matching_features": [
        "Adult obesity population",
        "High-risk comorbidities",
        "Specialist-service delivery",
        "Comparable weight-loss outcome"
      ],
      "differences": [
        "Theoretical asset has less mature long-term evidence",
        "Comparator evidence is less developed",
        "Cardiovascular outcomes are unavailable"
      ],
      "historical_restrictions": [
        "Specialist weight-management service",
        "Defined treatment duration",
        "Stopping or reassessment rule"
      ]
    },
    {
      "case_id": "TA1026",
      "asset_name": "Tirzepatide",
      "recommendation_class": "recommended_with_restrictions",
      "final_retrieval_score": 0.78,
      "matching_features": [
        "Adult obesity population",
        "Similar treatment pathway",
        "Specialist-service delivery",
        "Comparable clinical outcome"
      ],
      "differences": [
        "Different mechanism",
        "Different comparator assumptions",
        "Different economic model structure"
      ],
      "historical_restrictions": [
        "Defined eligibility criteria",
        "Treatment response reassessment",
        "Structured service pathway"
      ]
    }
  ],
  "retrieved_evidence_passages": [
    {
      "chunk_id": "TA875_P42_C03",
      "case_id": "TA875",
      "text": "The committee considered the long-term treatment benefit uncertain.",
      "source_role": "NICE committee",
      "document_type": "Committee paper",
      "section": "Economic modelling",
      "page_start": 42,
      "page_end": 42,
      "driver_tags": [
        "durability",
        "economic_uncertainty"
      ]
    },
    {
      "chunk_id": "TA1026_P38_C02",
      "case_id": "TA1026",
      "text": "The committee considered the implications of treatment duration and response-based continuation.",
      "source_role": "NICE committee",
      "document_type": "Committee paper",
      "section": "Committee considerations",
      "page_start": 38,
      "page_end": 38,
      "driver_tags": [
        "treatment_duration",
        "stopping_rule"
      ]
    },
    {
      "chunk_id": "TA875_P15_C01",
      "case_id": "TA875",
      "text": "Treatment was considered in the context of a specialist weight-management service.",
      "source_role": "NICE",
      "document_type": "Final guidance",
      "section": "Recommendations",
      "page_start": 15,
      "page_end": 15,
      "driver_tags": [
        "implementation",
        "specialist_service"
      ]
    }
  ],
  "retrieval_warnings": [
    {
      "code": "MISSING_ACTIVE_COMPARATOR",
      "category": "MISSING_ACTIVE_COMPARATOR",
      "severity": "high",
      "message": "No direct active-comparator evidence was supplied."
    },
    {
      "code": "LIMITED_DURABILITY",
      "category": "LIMITED_DURABILITY",
      "severity": "high",
      "message": "Long-term weight-maintenance and withdrawal evidence is limited."
    },
    {
      "code": "MISSING_CARDIOVASCULAR_DATA",
      "category": "MISSING_CARDIOVASCULAR_DATA",
      "severity": "medium",
      "message": "Cardiovascular-outcome evidence is not available."
    },
    {
      "code": "UNVALIDATED_ICER",
      "category": "UNVALIDATED_ICER",
      "severity": "medium",
      "message": "The ICER was supplied by the company and has not been independently validated."
    }
  ]
}

Produce positive_drivers, negative_drivers, evidence_gaps, suggested_restrictions, preliminary_recommendation and reasoning_narrative as a single JSON object matching the supplied schema.
```

## C. Exact schema text (`_payload_json_schema_text()`)

```json
{
  "$defs": {
    "ConfidenceLevel": {
      "enum": [
        "low",
        "low_to_moderate",
        "moderate",
        "moderate_to_high",
        "high"
      ],
      "title": "ConfidenceLevel",
      "type": "string"
    },
    "Driver": {
      "additionalProperties": false,
      "properties": {
        "driver": {
          "description": "Short statement of the factor, e.g. 'Strong reported weight-loss efficacy'.",
          "title": "Driver",
          "type": "string"
        },
        "importance": {
          "$ref": "#/$defs/Importance"
        },
        "evidence_status": {
          "$ref": "#/$defs/EvidenceStatus"
        },
        "rationale": {
          "description": "Why this factor counts as a driver, grounded in the packet.",
          "title": "Rationale",
          "type": "string"
        },
        "sources": {
          "items": {
            "$ref": "#/$defs/SourceRef"
          },
          "title": "Sources",
          "type": "array"
        }
      },
      "required": [
        "driver",
        "importance",
        "evidence_status",
        "rationale"
      ],
      "title": "Driver",
      "type": "object"
    },
    "EvidenceGap": {
      "additionalProperties": false,
      "properties": {
        "gap": {
          "title": "Gap",
          "type": "string"
        },
        "status": {
          "$ref": "#/$defs/GapStatus"
        },
        "importance": {
          "$ref": "#/$defs/Importance"
        },
        "likely_impact": {
          "description": "How this gap could affect the recommendation.",
          "title": "Likely Impact",
          "type": "string"
        },
        "recommended_action": {
          "description": "What evidence would resolve the gap.",
          "title": "Recommended Action",
          "type": "string"
        },
        "sources": {
          "items": {
            "$ref": "#/$defs/SourceRef"
          },
          "title": "Sources",
          "type": "array"
        }
      },
      "required": [
        "gap",
        "status",
        "importance",
        "likely_impact",
        "recommended_action"
      ],
      "title": "EvidenceGap",
      "type": "object"
    },
    "EvidenceStatus": {
      "enum": [
        "reported",
        "estimated",
        "planned",
        "assumed",
        "missing",
        "confidential",
        "not_available"
      ],
      "title": "EvidenceStatus",
      "type": "string"
    },
    "GapStatus": {
      "enum": [
        "missing",
        "weak",
        "conflicting"
      ],
      "title": "GapStatus",
      "type": "string"
    },
    "Importance": {
      "enum": [
        "high",
        "medium",
        "low"
      ],
      "title": "Importance",
      "type": "string"
    },
    "InferenceStatus": {
      "description": "How confidently a suggested restriction is grounded, per report\nsection 3.7 / 4.1 ('historical basis and inference status').",
      "enum": [
        "directly_precedented",
        "pattern_inferred",
        "speculative"
      ],
      "title": "InferenceStatus",
      "type": "string"
    },
    "PreliminaryRecommendation": {
      "additionalProperties": false,
      "properties": {
        "category": {
          "$ref": "#/$defs/RecommendationCategory"
        },
        "rationale": {
          "title": "Rationale",
          "type": "string"
        },
        "confidence": {
          "$ref": "#/$defs/ConfidenceLevel"
        },
        "severity_modifier": {
          "$ref": "#/$defs/SeverityModifierAssessment"
        },
        "disclaimer": {
          "default": "Preliminary, unverified interpretation for hackathon prototype purposes only. Not a statistically validated probability and not an official NICE decision.",
          "title": "Disclaimer",
          "type": "string"
        }
      },
      "required": [
        "category",
        "rationale",
        "confidence"
      ],
      "title": "PreliminaryRecommendation",
      "type": "object"
    },
    "RecommendationCategory": {
      "enum": [
        "recommended",
        "recommended_with_restrictions",
        "recommended_only_in_research_or_with_special_arrangements",
        "managed_access",
        "not_recommended",
        "uncertain_insufficient_evidence"
      ],
      "title": "RecommendationCategory",
      "type": "string"
    },
    "SeverityModifierAssessment": {
      "additionalProperties": false,
      "description": "PMG36 Chapter 6: committees may apply a QALY severity weight\n(1.2x or 1.7x, based on QALY shortfall) when evaluating uncertain or\nborderline cost-effectiveness evidence. This is a preliminary,\nunverified read of whether the asset's profile plausibly falls into\nthat territory \u2014 not a QALY-shortfall calculation, which Workstream 3\nhas no data to perform.",
      "properties": {
        "weight": {
          "$ref": "#/$defs/SeverityModifierWeight",
          "default": "not_assessed"
        },
        "rationale": {
          "description": "Why this weight (or NOT_ASSESSED/NONE) was judged plausible, referencing condition severity/QALY-shortfall signals in the packet, per PMG36 Ch.6.",
          "title": "Rationale",
          "type": "string"
        },
        "sources": {
          "items": {
            "$ref": "#/$defs/SourceRef"
          },
          "title": "Sources",
          "type": "array"
        }
      },
      "required": [
        "rationale"
      ],
      "title": "SeverityModifierAssessment",
      "type": "object"
    },
    "SeverityModifierWeight": {
      "description": "PMG36 (NICE health technology evaluations: the manual), Chapter 6:\nthe severity modifier applies a QALY weight of 1.2x or 1.7x depending\non the estimated QALY shortfall for the condition, replacing the old\nend-of-life criteria. NONE means the modifier was considered but not\njudged applicable; NOT_ASSESSED means there was insufficient\ninformation in the packet to judge it at all.",
      "enum": [
        "not_assessed",
        "none",
        "1.2x",
        "1.7x"
      ],
      "title": "SeverityModifierWeight",
      "type": "string"
    },
    "SourceRef": {
      "additionalProperties": false,
      "description": "A citation back into the EvidencePacket. Workstream 3 does not\nvalidate these \u2014 that is Workstream 4's job \u2014 it only records\nwhich packet item(s) it drew the claim from.",
      "properties": {
        "chunk_id": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "retrieved_evidence.chunk_id this claim is drawn from, if any.",
          "title": "Chunk Id"
        },
        "case_id": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "precedents.case_id this claim is drawn from, if any.",
          "title": "Case Id"
        },
        "note": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "e.g. 'asset profile field: mean_weight_loss'.",
          "title": "Note"
        }
      },
      "title": "SourceRef",
      "type": "object"
    },
    "SuggestedRestriction": {
      "additionalProperties": false,
      "properties": {
        "restriction": {
          "title": "Restriction",
          "type": "string"
        },
        "historical_basis": {
          "description": "Which precedent(s)/pattern this restriction is drawn from.",
          "title": "Historical Basis",
          "type": "string"
        },
        "inference_status": {
          "$ref": "#/$defs/InferenceStatus"
        },
        "sources": {
          "items": {
            "$ref": "#/$defs/SourceRef"
          },
          "title": "Sources",
          "type": "array"
        }
      },
      "required": [
        "restriction",
        "historical_basis",
        "inference_status"
      ],
      "title": "SuggestedRestriction",
      "type": "object"
    }
  },
  "additionalProperties": false,
  "description": "The subset of ReasoningOutput the LLM is responsible for.\nprecedent_comparison, request_id, generated_by and model_used are\nfilled in by code, not the model.",
  "properties": {
    "positive_drivers": {
      "items": {
        "$ref": "#/$defs/Driver"
      },
      "title": "Positive Drivers",
      "type": "array"
    },
    "negative_drivers": {
      "items": {
        "$ref": "#/$defs/Driver"
      },
      "title": "Negative Drivers",
      "type": "array"
    },
    "evidence_gaps": {
      "items": {
        "$ref": "#/$defs/EvidenceGap"
      },
      "title": "Evidence Gaps",
      "type": "array"
    },
    "suggested_restrictions": {
      "items": {
        "$ref": "#/$defs/SuggestedRestriction"
      },
      "title": "Suggested Restrictions",
      "type": "array"
    },
    "preliminary_recommendation": {
      "$ref": "#/$defs/PreliminaryRecommendation"
    },
    "reasoning_narrative": {
      "title": "Reasoning Narrative",
      "type": "string"
    }
  },
  "required": [
    "preliminary_recommendation",
    "reasoning_narrative"
  ],
  "title": "LLMReasoningPayload",
  "type": "object"
}
```

## D. Exact combined request

`ReasoningAgent.run()` → `GeminiReasoningClient.generate(SYSTEM_PROMPT, user_prompt)` builds:

```text
system_with_schema = SYSTEM_PROMPT + "\n\n" +
    "Return exactly one JSON object that conforms to this JSON Schema (no markdown, no code fences, no prose before or after):\n" +
    _payload_json_schema_text()

messages = [
    {"role": "system", "content": system_with_schema},
    {"role": "user",   "content": user_prompt},
]

# GeminiClient.generate_json(messages, timeout=GEMINI_TIMEOUT_SECONDS):
contents = [m["content"] for m in messages]      # -> [system_with_schema, user_prompt]
self._model.generate_content(contents, request_options={'timeout': 300})
# generation_config (fixed at model construction): temperature=0.1, response_mime_type='application/json'
```

Final `system` content length: **14,431 chars (~3,608 tok)**  
Final `user` content length: **6,450 chars (~1,612 tok)**  
Request input total: **20,881 chars (~5,220 tok)**

---

## STEP 1 — traced call path (from code, not inferred)

```
pipeline/ui_adapter.run_uploaded_analysis(..., use_mock_reasoning)      # Streamlit entry
  └─ pipeline/orchestrator.reason_over_packet(packet, use_mock, model)
       use_mock = use_mock_reasoning; if None -> (not os.environ.get("GEMINI_API_KEY"))
       └─ ReasoningAgent(model=model, use_mock=use_mock)
            __init__: if not use_mock -> self._client = GeminiReasoningClient(api_key=None, model=model)
                                          self._model_name = self._client.model
            └─ ReasoningAgent.run(packet):
                 precedent_comparison = build_precedent_comparison(packet)          # deterministic, no LLM
                 user_prompt = build_user_prompt(packet, precedent_comparison)      # prompts.py
                 llm_payload = self._client.generate(SYSTEM_PROMPT, user_prompt)    # llm_agent.py
                    └─ GeminiReasoningClient.generate(system_prompt, user_prompt):
                         system_with_schema = system_prompt + "\n\n" + <wrapper> + _payload_json_schema_text()
                         messages = [ {"role":"system","content":system_with_schema},
                                      {"role":"user","content":user_prompt} ]
                         for attempt in range(max(1, GEMINI_MAX_RETRIES)):          # 3
                             data = self._client.generate_json(messages, timeout=GEMINI_TIMEOUT_SECONDS)
                             try: return LLMReasoningPayload.model_validate(data)
                             except ValidationError: last_error = e
                             if attempt < attempts-1: time.sleep(GEMINI_RETRY_DELAY_SECONDS*(attempt+1))
                         raise RuntimeError(...)
                            └─ hta_predictor/llm_client.GeminiClient.generate_json(messages, timeout):
                                 contents = [m["content"] for m in messages]        # [system_with_schema, user_prompt]
                                 response = self._model.generate_content(contents, request_options={"timeout": timeout})
                                 if not response.text: raise ValueError("Empty response from Gemini")
                                 return json.loads(response.text)                   # NO internal retry
```

`generation_config` is fixed when the model object is built in `GeminiClient.__post_init__`:
`temperature=GEMINI_TEMPERATURE` (0.1), `response_mime_type="application/json"`. No `response_schema`, no `max_output_tokens`, no `candidate_count`.

Non-Streamlit entry points reach the identical `GeminiReasoningClient.generate(...)`:
`examples/run_example.py` and `scripts/run_pipeline.py` → `pipeline.orchestrator.run_pipeline` → `reason_over_packet`.

---

## STEP 6 — EvidencePacket inspection (fixture `REQ-001`)

```
Number of precedents:                     2      (packet.precedents)
Number of retrieved evidence passages:    3      (packet.retrieved_evidence)
Number of retrieval queries:              4      (packet.retrieval_queries — NOT sent to the LLM)
Number of retrieval warnings:             4      (packet.retrieval_warnings — all sent)
Number of source references:             6 precedent source_references entries (NOT sent)
                                       + 3 evidence `source` objects (sent, flattened to source_* fields)
Number of top-level packet fields:        9      request_id, created_at, knowledge_base, asset,
                                                 retrieval_queries, precedents, retrieved_evidence,
                                                 retrieval_warnings, retrieval_quality
Number of asset fields populated:        16
Fixture file on disk:                 7,917 bytes
Full packet re-serialized (indent=2): 9,126 chars   (compact: 6,601 chars)
```

Per-key size of the **full** packet (indent=2 JSON), largest first:

| Packet key | Chars | Sent to Gemini? |
|---|--:|---|
| `retrieved_evidence` | 1,885 | partially — flattened, `retrieval{}` + `source_file`/`document_id` dropped |
| `precedents` | 1,825 | partially — 7 of ~13 fields kept per precedent; `feature_similarity`, `structured_similarity`, `semantic_relevance`, `source_quality`, `source_references`, `rank` dropped |
| `asset` | 1,364 | **yes — in full** (`model_dump(exclude_none=True)`) |
| `retrieval_warnings` | 677 | **yes — in full**, plus a `category` key added (= `code`, see Duplication #6) |
| `retrieval_queries` | 665 | no |
| `knowledge_base` | 200 | no |
| `retrieval_quality` | 173 | no |
| `created_at` | 27 | no |
| `request_id` | 9 | yes (echoed, then ignored by code) |

Within `retrieved_evidence`: **actual `text` content = 245 chars; wrapper/metadata = 1,640 chars** (≈ 87% of the block is scaffolding, not evidence). In the user prompt the same three passages expand to 1,186 chars because more indentation is added but `retrieval{}` is dropped.

Biggest token contributors **from packet data**: `asset_profile` (~396 tok), `all_precedents_in_packet` (~330 tok), `retrieved_evidence_passages` (~296 tok), `retrieval_warnings` (~192 tok), `precedent_comparison_already_computed` (~164 tok). Combined packet-derived payload ≈ **1,526 tok** — only **29%** of the request. The other 71% is fixed scaffolding (schema + rules + system role).

---

## STEP 7 — duplication found (nothing removed)

**1. Full JSON Schema embedded in the prompt while structured-output mode is unused**
- Repeated content: `_payload_json_schema_text()` = `LLMReasoningPayload.model_json_schema()` pretty-printed, incl. `$defs`, `title` on every field, `description` strings, `anyOf`/`null` unions, defaults.
- Where: appended to the system message by `GeminiReasoningClient.generate()`.
- Approx tokens: **~2,361 (45% of the whole request).**
- Necessary? The model needs the shape, but not this representation. `response_mime_type="application/json"` is set but `response_schema=` is **not**, so Gemini's native constrained decoding is not being used. Passing the schema via `GenerationConfig(response_schema=...)` costs **0 prompt tokens**. A compact hand-authored shape or one filled example would be ~400–600 tok. So ~1,800–2,360 tok here is avoidable.

**2. `FIELD_VALUE_CONSTRAINTS` restates enum values already in the schema**
- Repeated content: every enum list (`Importance`, `EvidenceStatus`, `GapStatus`, `InferenceStatus`, `RecommendationCategory`, `ConfidenceLevel`, `SeverityModifierWeight`) — verbatim the same literals as `$defs.*.enum` in the embedded schema.
- Where: `prompts.py::FIELD_VALUE_CONSTRAINTS`, inlined into `SYSTEM_PROMPT`.
- Approx tokens: **~288.**
- Necessary? Only as a workaround for the model ignoring the in-prompt schema (it emitted `evidence_gaps[].status="not_available"` once). With native `response_schema` it is fully redundant. Even today it duplicates ~40 enum tokens twice.

**3. "Return one JSON object, no prose/markdown/fences" repeated 4×**
- Where: (a) `PROMPT_RULES` last bullet, (b) `SYSTEM_PROMPT` closing paragraph, (c) the schema-wrapper instruction line prepended in `generate()`, (d) `build_user_prompt` closing sentence.
- Approx tokens: **~90–110 total; ~70 redundant.**
- Necessary? One statement suffices; `response_mime_type=application/json` already forces JSON.

**4. `request_id` echoed into the user payload**
- Where: `payload["request_id"] = packet.request_id` in `build_user_prompt`.
- Approx tokens: **~7.**
- Necessary? No. `agent.py` sets `ReasoningOutput.request_id = packet.request_id` from code; the model's copy is discarded.

**5. Closest precedent appears twice in the user prompt**
- Repeated content: TA875's `matching_features`, `differences`, `historical_restrictions` are in `precedent_comparison_already_computed` (copied there by `build_precedent_comparison`) **and again** as `all_precedents_in_packet[0]`.
- Where: `build_user_prompt` payload keys `precedent_comparison_already_computed` + `all_precedents_in_packet`.
- Approx tokens: **~120–150 duplicated** (the three shared arrays).
- Necessary? Partly — the comparison block adds `similarity_score` + `other_precedents_considered`. The three arrays could be dropped from one of the two places.

**6. `retrieval_warnings[].category` == `retrieval_warnings[].code`**
- Repeated content: `RetrievalWarning.normalize_warning_code` fills `category` from `code` (or vice-versa); `w.model_dump()` then emits both identical strings for all 4 warnings.
- Where: `schema.py` model-validator → `build_user_prompt` `warnings = [w.model_dump() ...]`.
- Approx tokens: **~40** (4 × a repeated SCREAMING_CASE token + key).
- Necessary? No — one of the two keys is enough for the model.

**7. Schema `description` text duplicates prose rules**
- Repeated content: `SeverityModifierAssessment`/`SeverityModifierWeight` descriptions restate PMG36 Ch.6 severity-modifier guidance already spelled out in `PMG36_ALIGNMENT_RULES`; `SourceRef` description restates the citation rule from `PROMPT_RULES`.
- Where: inside the embedded schema JSON.
- Approx tokens: **~120.**
- Necessary? No; these `description` strings exist for developers, not the model.

Total identifiable duplication/low-value scaffolding that could be removed with no loss of task fidelity: **~2,700–3,000 input tokens per request** (dominated by #1).

---

## STEP 8 — retry audit

Configured (defaults in `hta_predictor/config.py`, and `.env` sets the same values):
```
GEMINI_MAX_RETRIES        = 3      (env GEMINI_MAX_RETRIES, default "3")
GEMINI_RETRY_DELAY_SECONDS = 2.0   (env, default "2.0")   -> sleeps 2s, then 4s between attempts
GEMINI_TIMEOUT_SECONDS    = 300    (env, default "300")   -> per-attempt wall-clock timeout
```

`GeminiReasoningClient.generate()` loop: `attempts = max(1, GEMINI_MAX_RETRIES) = 3`.
`GeminiClient.generate_json()` has **no** internal retry (one `generate_content` per call).

```
Maximum API calls for ONE ReasoningAgent.run():          3
Does every retry resend the complete system prompt?      YES  (same `messages` list, unchanged)
Does every retry resend the complete user prompt?        YES
Does every retry resend the schema?                      YES  (it is inside system_with_schema)
Is the retry corrective (does it tell the model what failed)?  NO — byte-identical request each attempt
Retry triggers: json.JSONDecodeError, any Exception from generate_json
                (transport/HTTP/quota/empty-response), and pydantic ValidationError
```

Because the request is identical every attempt and `temperature=0.1`, a deterministic failure
(e.g. a wrong enum, or a 429) is likely to reproduce, so retries frequently just burn 2 extra
requests for no gain.

Worst-case **input** tokens per user analysis:
```
single-request input tokens  ×  attempts
  ~5,220                      ×  3          =  ~15,660 input tokens
```

Distinguishing the axes (only what the code/API actually define — no guessed quota numbers):

| Axis | Value from this project / the live API |
|---|---|
| input tokens / request | ~5,220 (estimate, this fixture) |
| input tokens / analysis | ~5,220 (1 attempt) … ~15,660 (3 attempts) |
| output tokens / request | not capped (`max_output_tokens` unset); a populated `LLMReasoningPayload` is typically ~600–1,500 tok — **estimate**, not measured (no API call) |
| requests / analysis | 1 (min) / 1–2 (typical) / 3 (max) |
| requests / day (free tier) | **20** for the resolved model — value observed in the live 429 body (`GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 20, model: gemini-3.7-flash`); not defined anywhere in the repo |
| tokens / day, RPM, TPM | not defined in the repo; not asserted here |

---

## STEP 9 — Streamlit call count

Path: `app.py` → (button `run`) → `pipeline.ui_adapter.run_uploaded_analysis(saved_path, use_mock_reasoning=mock, on_stage=...)`
→ `reason_over_packet(packet, use_mock=use_mock_reasoning)` → `ReasoningAgent(...).run(packet)`
→ `GeminiReasoningClient.generate(...)` → 1–3 × `generate_content`.

```
One "Run HTA Analysis" click  ->  1 WS3 reasoning invocation  ->  1 to 3 Gemini API calls
                                  (1 + up to 2 retries)
```

Details:
- **Default is mock.** `mock = st.toggle("Use deterministic mock reasoning", value=True)` → out of the box a click makes **0** Gemini calls. A Gemini call happens only when the user unticks the toggle.
- **No duplicate call inside one click.** The reasoning work is guarded by `if run:` where `run = st.button(...)`, which is `True` only on the single rerun immediately after the click. Widget-triggered reruns (toggling, re-uploading) re-execute the whole script but `run` is `False`, so WS3 does not re-fire.
- **No retry at the Streamlit layer.** The `try/except` around `run_uploaded_analysis` catches, shows `st.error`, and returns — it does not loop or re-invoke.
- **No caching / no session_state guard.** Nothing memoises the result. Clicking "Run HTA Analysis" again (e.g. after an error, or to "try once more") runs the entire pipeline again → another 1–3 calls. Rapid double-clicking before the first run finishes can enqueue a second full run.
- **Only one Gemini touch-point in this path.** `prepare_upload` (ingestion), `normalize_asset`, `ensure_lancedb_index`, and `retrieve_evidence` use PDF parsing + local hashing embeddings + LanceDB — no LLM. The M3 Gemini evidence-extractor (`hta_predictor/evidence_extraction.py`) is **not** on the Streamlit "Run HTA Analysis" path.

So per deliberate real-reasoning click: **1–3 requests**. Impatience (retries visible as slowness → user clicks again) is the main way one "analysis" becomes 4–6+ requests.

---

## STEP 10 — is the prompt reasonable?

| Question | Assessment |
|---|---|
| Appropriately sized? | **Borderline.** ~5.2k input tok for this task is not extreme, but ~71% of it is fixed scaffolding and ~45% is one avoidable artefact (the embedded schema). A tight version of the same task is ~1.8–2.3k tok. |
| Too much retrieved evidence? | **No — not in this fixture.** 3 passages, 245 chars of real text (~61 tok). The wrapper around it is 4–7× the content, and it will scale badly: a production packet with 15–20 passages × the current per-passage metadata would add ~1.5–2k tok of mostly scaffolding. The evidence *text* is never the problem; the per-item citation boilerplate is. |
| Schema unnecessarily duplicated? | **Yes.** Embedded full `model_json_schema()` (~2,361 tok) **and** a prose enum restatement (~288 tok) **and** schema `description`s that echo the rules. Native `response_schema` would zero out the first; the second becomes redundant. |
| Retries too aggressive? | **Yes, for a 20-requests/day tier.** 3 identical, non-corrective attempts turn one logical analysis into up to 3 of 20 daily requests; a deterministic failure (bad enum, 429, safety block) reproduces and wastes all 3. |
| Could the task be done with far fewer tokens? | **Yes.** Removing the embedded schema (native structured output), trimming the enum restatement, de-duplicating the "JSON only" instruction, dropping `request_id`, collapsing the double precedent listing and the `code`/`category` twin, and slimming the per-passage metadata → **~1,800–2,300 input tok/request (~55–65% reduction)** with the same output contract. Capping `max_output_tokens` and reducing retries to 2 (corrective) roughly halves worst-case per-analysis spend. |

---

## FINAL REPORT

### 1. Exact prompt
See **A** (system), **A2** (schema-wrapper line), **B** (user), **C** (schema), **D** (assembly) above — reproduced verbatim from `SYSTEM_PROMPT`, `build_user_prompt()`, `_payload_json_schema_text()` and `GeminiReasoningClient.generate()`.

### 2. Token breakdown (estimate, chars/4; ±~20%)
```
system_with_schema ......... 14,431 chars  ~3,608 tok
  SYSTEM_PROMPT (role text) . ~1,247 chars   ~312 tok
  PROMPT_RULES .............. ..568 chars   ~142 tok
  PMG36_ALIGNMENT_RULES ..... 1,895 chars   ~474 tok
  FIELD_VALUE_CONSTRAINTS ... 1,152 chars   ~288 tok
  schema-wrapper line ....... ..122 chars    ~30 tok
  JSON Schema text .......... 9,445 chars ~2,361 tok
user_prompt ................  6,450 chars  ~1,612 tok
  preamble ................. ..158 chars    ~40 tok
  asset_profile ............ 1,586 chars   ~396 tok
  precedent_comparison ..... ..657 chars   ~164 tok
  all_precedents_in_packet .. 1,319 chars   ~330 tok
  retrieved_evidence_passages 1,186 chars   ~296 tok
  retrieval_warnings ....... ..767 chars   ~192 tok
  closing instruction ...... ..189 chars    ~47 tok
------------------------------------------------------
REQUEST INPUT TOTAL ........ 20,881 chars  ~5,220 tok   (per attempt)
OUTPUT ..................... not measured (no API call); est. ~600–1,500 tok
```

### 3. Largest contributors (top 10, whole request)
| # | Component | ~Tokens | % |
|--:|---|--:|--:|
| 1 | Embedded JSON Schema (`_payload_json_schema_text`) | 2,361 | 45.2% |
| 2 | `PMG36_ALIGNMENT_RULES` | 474 | 9.1% |
| 3 | `asset_profile` JSON | 396 | 7.6% |
| 4 | `all_precedents_in_packet` JSON | 330 | 6.3% |
| 5 | System role/instructions (SYSTEM_PROMPT minus sub-blocks) | 312 | 6.0% |
| 6 | `retrieved_evidence_passages` JSON | 296 | 5.7% |
| 7 | `FIELD_VALUE_CONSTRAINTS` (enum restatement) | 288 | 5.5% |
| 8 | `retrieval_warnings` JSON | 192 | 3.7% |
| 9 | `precedent_comparison_already_computed` JSON | 164 | 3.1% |
| 10 | `PROMPT_RULES` | 142 | 2.7% |

### 4. Duplication (see STEP 7)
Embedded schema vs unused `response_schema` (~2,361 tok) · enum values restated in `FIELD_VALUE_CONSTRAINTS` (~288) · "JSON only" instruction ×4 (~70 redundant) · closest precedent listed twice (~120–150) · `code`==`category` in every warning (~40) · schema `description`s echo the rules (~120) · `request_id` echoed then ignored (~7). **Removable ≈ 2,700–3,000 tok/request.**

### 5. Retry multiplication
```
Minimum   : 1 request  (~5,220 input tok)
Typical   : 1–2 requests (~5,220–10,440 input tok)   [retry on a transient/invalid response]
Maximum   : 3 requests  (~15,660 input tok)          [GEMINI_MAX_RETRIES = 3]
```
Every retry resends the full system prompt + full user prompt + full schema, unchanged and non-corrective.

### 6. Streamlit call count
`1 deliberate real-reasoning click → 1 reasoning invocation → 1–3 Gemini requests`.
Default toggle = mock → `0` requests. No in-click duplication, no UI-level retry, no caching; each additional click is another 1–3 requests.

### 7. Quota explanation — why the free-tier quota disappears fast
The 429 that blocked the migration was **`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, limit 20 requests/day** for `gemini-3.7-flash` (what `gemini-flash-latest` resolves to). It is a **request-count** cap, not a token cap, so what exhausts it is the **number of `generate_content` calls**, which are inflated by:
1. **Retry fan-out** — `GEMINI_MAX_RETRIES=3` means each analysis is up to 3 requests, and because retries resend an identical prompt at `temperature=0.1`, a deterministic failure (bad enum → `ValidationError`; or a prior 429; or a safety block) reproduces and consumes all 3.
2. **Manual re-runs** — no caching / no session guard, so an impatient user (each call is a ~5k-token request over a slow free-tier model, plus 2s+4s retry sleeps) clicks "Run HTA Analysis" again, adding another 1–3.
3. **Shared budget** — the same API key and model are used by M3 extraction, M2.5 verification and benchmarking; anything else run that day also draws down the 20.
4. **Prior spend** — the provider-selection probe and the migration verification already used part of the 20 before normal use began.
Token size is a **secondary** pressure: it does not drive the 20/day request cap, but it makes each scarce request heavier, pushes against the per-minute TPM limit (3 rapid retries), and would burn a separate tokens/day allowance faster than necessary. Net: **~3–7 "analyses" per day** on the free tier before exhaustion, and as few as ~2 if retries fire.

### 8. Optimization opportunities (NOT implemented)
1. **Use Gemini native structured output**: pass a schema to `GenerationConfig(response_schema=...)` instead of embedding `_payload_json_schema_text()` in the prompt. −~1,800–2,360 tok/request; also lets Gemini constrain decoding so `ValidationError` retries largely disappear. (Requires a schema-aware call path or a change to the shared `GeminiClient` — flagged only.)
2. **If schema must stay in-prompt**: send a compact hand-written shape or a single filled JSON example (~400–600 tok) rather than `model_json_schema()` with `$defs`/`title`/`description`/`anyOf`.
3. **Drop or shrink `FIELD_VALUE_CONSTRAINTS`** once the schema is enforced natively; if kept, reduce to the one field the model actually got wrong (`evidence_gaps[].status`). −~250 tok.
4. **State "return one JSON object, no prose" once.** −~70 tok.
5. **Remove `request_id`** from the user payload. −~7 tok.
6. **De-duplicate precedents**: drop `matching_features`/`differences`/`historical_restrictions` from either `precedent_comparison_already_computed` or `all_precedents_in_packet[closest]`. −~120–150 tok.
7. **Emit one of `code`/`category`** per warning, not both. −~40 tok.
8. **Slim per-passage evidence metadata** to `{chunk_id, case_id, text}` (+ `source_role` if needed for the "weigh company vs committee" rule); fold page refs into a short `cite` string. −~150–400 tok now, much more on real packets.
9. **Tighten `PMG36_ALIGNMENT_RULES`** ~30–40% without losing the operative constraints. −~150–190 tok.
10. **Set `max_output_tokens`** (e.g. 2048) to bound the output side and avoid runaway generations.
11. **Retries**: reduce reasoning-path attempts to 2, and make attempt 2 *corrective* (append the `ValidationError`/`JSONDecodeError` text and the offending output) so it can actually succeed; do not retry a deterministic `ValidationError` with a byte-identical request.
12. **Streamlit guard**: `st.form` or an `st.session_state` in-flight flag to stop double-clicks; `@st.cache_data` keyed on a packet hash so re-runs of the same input cost 0 requests.

### 9. Recommendation

```
Current:
  ~5,220 input tokens / request   (schema ~2,360 of that; scaffolding ~71%)
  up to 3 attempts / analysis     -> worst case ~15,660 input tokens / analysis
  output not capped
  1 UI click -> 1–3 requests; no caching

Target:
  ~1,800–2,300 input tokens / request
      - schema via native response_schema (0 prompt tokens) OR one compact example
      - enum restatement removed / minimised
      - single "JSON only" instruction
      - leaner precedent + evidence + warning payload
  maximum 2 attempts / analysis, 2nd attempt corrective
      -> worst case ~4,000–4,600 input tokens / analysis
  max_output_tokens ~2048
  1 UI click -> 1–2 requests; identical input served from cache
```

This is an audit only — no production code, prompts, schema, or config were changed.
