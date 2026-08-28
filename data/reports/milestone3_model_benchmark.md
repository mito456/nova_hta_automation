# Milestone 3 — Model Benchmark Report

**Date**: 2026-08-23 08:45:05 UTC
**Documents tested**: 10
**Batch size**: 2
**Free models only**: Yes

## Models Tested

| Model | Provider | Evidence Items | Verified | Conflicts | Review | Failed Batches | Avg Latency |
|-------|----------|---------------|----------|-----------|--------|----------------|-------------|
| gemini-3.7-flash | gemini | 22 | 18 | 4 | 2 | 0 | 13.6s |
| gemini-3.6-flash | gemini | 10 | 8 | 2 | 9 | 0 | 14.6s |
| gemini-3.5-flash | gemini | 26 | 16 | 10 | 9 | 0 | 15.7s |

## gemini-3.7-flash

- Total API calls: 5
- Total latency: 68.1s
- Quote verification rate: 100.0%
- Fields extracted:
  - icer: 3
  - costs: 3
  - patient_population: 2
  - magnitude_of_benefit: 2
  - resource_use: 2
  - uncertainty: 2
  - recommendation: 1
  - intervention: 1
  - comparator: 1
  - evidence_duration: 1
  - clinical_effectiveness: 1
  - economic_evidence: 1
  - subgroup_information: 1
  - real_world_evidence: 1

## gemini-3.6-flash

- Total API calls: 5
- Total latency: 72.8s
- Quote verification rate: 100.0%
- Fields extracted:
  - patient_population: 2
  - clinical_effectiveness: 2
  - recommendation: 1
  - intervention: 1
  - costs: 1
  - resource_use: 1
  - evidence_duration: 1
  - real_world_evidence: 1

## gemini-3.5-flash

- Total API calls: 5
- Total latency: 78.7s
- Quote verification rate: 100.0%
- Fields extracted:
  - costs: 4
  - uncertainty: 4
  - patient_population: 2
  - clinical_effectiveness: 2
  - magnitude_of_benefit: 2
  - icer: 2
  - resource_use: 2
  - subgroup_information: 2
  - real_world_evidence: 2
  - recommendation: 1
  - intervention: 1
  - comparator: 1
  - evidence_duration: 1

## Recommendation

**Primary model**: `gemini-3.5-flash`
- 26 evidence items, 16 verified

**Fallback order**:
1. `gemini-3.7-flash` (22 items)
1. `gemini-3.6-flash` (10 items)
