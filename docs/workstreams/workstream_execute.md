# WORKSTREAM 2 — COMPLETE IMPLEMENTATION PROMPT

You are implementing and FINISHING **Workstream 2: Retrieval with LanceDB** in the existing HTA prototype.

Do NOT redesign the project from scratch.

First inspect the existing repository, current Workstream 1/ingestion code, tests, schemas, data artifacts, and any partially implemented Workstream 2 code. Reuse existing contracts and utilities wherever possible.

Your objective is to leave Workstream 2 in a **fully runnable, tested, integration-ready state**.

---

## 1. PRIMARY OBJECTIVE

Build a deterministic, explainable retrieval layer that accepts a normalized theoretical pharmaceutical asset and returns exactly one validated:

`EvidencePacket`

This packet is the ONLY public output of Workstream 2.

Downstream modules must consume:

`EvidencePacket`

and must NOT directly access:

* LanceDB
* PDFs
* JSONL files
* raw ingestion artifacts
* embedding models

Architecture:

```text
Company Input
     ↓
Asset Input Adapter
     ↓
Asset Normaliser
     ↓
LanceDB Retrieval Layer
     ├── appraisal_cases
     └── evidence_chunks
     ↓
Structured Precedent Ranking
     ↓
Focused Query Builder
     ↓
Vector + Keyword/FTS + Hybrid Retrieval
     ↓
Fusion + Deduplication + Diversity
     ↓
EvidencePacket Builder
     ↓
Validated EvidencePacket
     ↓
Workstream 3 / Verification / Prediction / Dashboard
```

The retrieval layer supplies evidence and context.

It does NOT:

* make the final HTA recommendation
* generate acceptance probabilities
* perform statistical prediction
* replace the reasoning agent
* invent missing clinical/economic values
* silently resolve conflicting evidence

---

# 2. FIRST STEP — INSPECT BEFORE CODING

Before modifying anything:

1. Inspect the repository structure.
2. Identify the current ingestion implementation.
3. Identify existing schemas/models.
4. Identify existing evidence/provenance utilities.
5. Identify existing retrieval code.
6. Identify current tests.
7. Identify available data artifacts.
8. Identify existing configuration/environment handling.
9. Identify partially implemented Workstream 2 files.
10. Determine which parts already satisfy the specification.

Do not duplicate existing functionality.

If an existing module performs a required function correctly, reuse it.

Do not delete working ingestion functionality merely to implement retrieval.

---

# 3. WORKSTREAM 2 BOUNDARY

The retrieval layer must be independent of the ingestion implementation.

Support two sources of canonical retrieval data:

```text
Mock Fixtures ─────────┐
                       ├──> Retrieval Interface ──> EvidencePacket
Real Ingestion Plugin ─┘
```

The real ingestion pipeline may still be under development.

Therefore Workstream 2 MUST be runnable using fixtures before real ingestion is complete.

Later, the ingestion publisher must be replaceable without changing retrieval logic.

---

# 4. REQUIRED TECHNOLOGY

Use:

* Python 3.11+
* LanceDB
* Pydantic
* NumPy
* PyArrow/Pandas only where useful
* Sentence Transformers or the project's approved embedding implementation
* pytest

Do NOT introduce:

* SQLite
* MongoDB
* another vector database
* an unnecessary external retrieval service
* an LLM-based unrestricted search system

LanceDB is the retrieval backend.

Hide LanceDB behind a small adapter/interface.

---

# 5. REQUIRED MODULE STRUCTURE

Use the existing repository conventions.

If these modules do not already exist, create the equivalent structure:

```text
retrieval/
├── contracts.py
├── models.py
├── normalisation.py
├── similarity.py
├── query_builder.py
├── lancedb_store.py
├── lancedb_setup.py
├── fusion.py
├── diversity.py
├── packet_builder.py
└── orchestrator.py
```

Potential script:

```text
scripts/build_lancedb_index.py
```

Tests:

```text
tests/
├── test_retrieval_contracts.py
├── test_retrieval_materializer.py
├── test_similarity.py
├── test_query_builder.py
├── test_fusion.py
├── test_diversity.py
├── test_packet_builder.py
├── test_lancedb_store.py
└── test_retrieval_integration.py
```

Adapt paths to the existing project rather than blindly creating duplicates.

---

# 6. FREEZE THE PUBLIC CONTRACT

Workstream 2 MUST expose:

```text
EvidencePacket
```

All downstream systems consume this object.

The object must be serializable to JSON.

Use Pydantic at the public boundary.

Required top-level fields:

```json
{
  "request_id": "...",
  "created_at": "...",
  "knowledge_base": {},
  "asset": {},
  "retrieval_queries": [],
  "precedents": [],
  "retrieved_evidence": [],
  "retrieval_warnings": [],
  "retrieval_quality": {}
}
```

Do not silently rename these fields.

Do not create a second competing output contract.

---

# 7. ASSET CONTRACT

The theoretical asset must support ALL 15 required parameters:

1. development_phase
2. mechanism
3. target_population
4. bmi_threshold
5. comorbidities
6. comparator
7. mean_weight_loss
8. trial_follow_up
9. safety_profile
10. treatment_duration
11. weight_regain_assumption
12. annual_price
13. icer
14. specialist_service_requirement
15. stopping_rule

Example structure:

```json
{
  "asset_name": "Project ABC-123",
  "development_phase": "Phase 3",
  "mechanism": "GLP-1/GIP dual receptor agonist",
  "target_population": "Adults with obesity",
  "bmi_threshold": {
    "value": 35,
    "unit": "kg/m2",
    "operator": ">="
  },
  "comorbidities": [],
  "comparator": [],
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
    "summary": "...",
    "status": "preliminary"
  },
  "treatment_duration": {
    "value": "...",
    "status": "company_assumption"
  },
  "weight_regain_assumption": {
    "value": "...",
    "status": "company_assumption"
  },
  "annual_price": {
    "minimum": null,
    "maximum": null,
    "currency": "GBP",
    "unit": "per patient per year",
    "status": "not_available"
  },
  "icer": {
    "value": null,
    "currency": "GBP",
    "unit": "per QALY",
    "status": "not_available",
    "validated": false
  },
  "specialist_service_requirement": {
    "value": null,
    "status": "not_available"
  },
  "stopping_rule": {
    "value": null,
    "status": "not_available"
  }
}
```

IMPORTANT:

If information is unavailable:

```json
"value": null,
"status": "not_available"
```

Never invent values.

Never remove missing fields.

---

# 8. KNOWLEDGE BASE METADATA

Every EvidencePacket must identify the retrieval knowledge base.

Include:

```json
"knowledge_base": {
  "version": "YYYY-MM-DD-vN",
  "backend": "LanceDB",
  "case_table": "appraisal_cases",
  "evidence_table": "evidence_chunks",
  "embedding_model": "...",
  "schema_version": "1.0"
}
```

The version must be configurable.

Do not hard-code a fake version throughout the codebase.

---

# 9. LANCEDB TABLE 1 — appraisal_cases

Create one row per historical appraisal.

Minimum fields:

```text
case_id
asset_name
therapy_area
appraisal_type
recommendation_class
population_age_group
population_text
bmi_threshold
comorbidities
comparator
mean_weight_loss_percent
trial_follow_up_weeks
treatment_duration_years
specialist_service_required
stopping_rule
annual_price
icer
evidence_maturity
restriction_labels
knowledge_base_version
```

An optional:

```text
raw_record
```

may preserve the original canonical object.

The table must support:

* filtering
* precedent retrieval
* structured similarity

---

# 10. LANCEDB TABLE 2 — evidence_chunks

Create one row per searchable evidence passage.

Minimum fields:

```text
chunk_id
case_id
asset_name
therapy_area
document_id
document_type
source_role
section
page_start
page_end
text
driver_tags
knowledge_base_version
vector
```

Also preserve provenance/quality fields where available:

```text
source_file
source_hash
asserted_by
stage
is_pre_decision
confidence
evidence_status
conflict_flag
redaction_flag
ocr_flag
duplicate_flag
```

Every retrieved passage must remain traceable to its source.

---

# 11. PROVENANCE IS NON-NEGOTIABLE

Every evidence passage returned to the reasoning layer must contain enough information to identify:

* source file
* document ID
* document type
* source role
* section
* page start
* page end
* case ID
* chunk ID

Never return anonymous evidence.

Never merge conflicting sources into one passage.

For example, company evidence and NICE committee reasoning must remain distinguishable.

---

# 12. SOURCE ROLES

Preserve source roles explicitly.

At minimum support:

```text
NICE
NICE committee
NICE final guidance
EAG
Company submission
Stakeholder
Economic model documentation
```

Use the project's existing vocabulary if one already exists.

Do not collapse source roles unnecessarily.

---

# 13. DOCUMENT/STAGE LEAKAGE CONTROL

Preserve existing leakage controls.

Predictive retrieval must not accidentally use post-decision information when pre-decision evidence is required.

Support:

```text
is_pre_decision
stage
```

The retrieval interface must allow stage filtering.

Post-decision evidence may be retained in the database but must be explicitly excluded when the retrieval request requires predictive/pre-decision evidence.

If excluded, make the reason auditable.

---

# 14. DETERMINISTIC CHUNKING

Create deterministic evidence chunks.

Prefer page-aware chunking.

Do not arbitrarily combine unrelated pages.

A chunk should retain:

* document ID
* page number
* chunk ordinal
* exact text
* stable hash/identifier

Chunk IDs must be deterministic.

Example:

```text
TA875_P42_C03
```

Re-running ingestion over unchanged content must produce the same chunk IDs.

---

# 15. BUNDLE/SECTION ATTRIBUTION

If the existing repository contains multi-document committee bundles or bundle section metadata, reuse it.

Each page must receive the correct constituent document metadata where possible.

Do not assign an entire committee bundle a single source role if existing metadata identifies different sections/documents.

Preserve:

* constituent document type
* asserted author
* stage
* pre-decision status

---

# 16. LANCEDB SETUP

Create a controlled database initialization path.

Example:

```text
data/lancedb
```

but make the path configurable.

Implement:

* database connection
* table creation
* vector index creation
* FTS index creation
* version metadata

Isolate LanceDB-version-specific API calls inside:

```text
lancedb_setup.py
```

Do not spread version-specific logic across retrieval modules.

---

# 17. DETERMINISTIC REBUILD

The first implementation should support deterministic rebuilds.

A rebuild must:

1. Build a new/temporary index.
2. Validate it.
3. Confirm expected tables/indexes exist.
4. Only then activate/replace the target index.

Do not leave half-built databases.

Repeated builds over identical inputs must produce:

* identical IDs
* identical metadata
* stable ranking where deterministic ordering is possible

---

# 18. RETRIEVAL INTERFACE

Create a read-only interface similar to:

```python
class RetrievalStore(Protocol):

    def find_cases(
        self,
        filters: dict,
        limit: int = 50
    ) -> list[dict]:
        ...

    def search_evidence(
        self,
        query: str,
        filters: dict,
        top_k: int = 10,
        mode: str = "hybrid"
    ) -> list[EvidencePassage]:
        ...
```

Implement:

```text
LanceRetrievalStore
MockRetrievalStore
```

The orchestrator must depend on `RetrievalStore`, NOT directly on LanceDB.

---

# 19. BROAD CASE RETRIEVAL

First retrieve a broad candidate set.

For the obesity prototype, filtering can include:

```text
therapy_area = Obesity
population_age_group = Adults
```

Do not over-filter based on missing values.

A case without an ICER may still be highly useful for:

* restrictions
* treatment duration
* stopping rules
* specialist services
* committee reasoning

---

# 20. STRUCTURED SIMILARITY

Calculate similarity in Python.

Do NOT ask an LLM to calculate similarity.

Support:

* numeric similarity
* Boolean similarity
* category similarity
* text similarity
* set/Jaccard similarity
* population similarity
* clinical similarity
* comparator similarity
* economic similarity
* implementation similarity
* treatment-duration similarity
* evidence-maturity similarity

Missing values receive:

```text
neutral/unknown
```

They must NOT receive a positive-match score.

---

# 21. SIMILARITY WEIGHTS

Use transparent configurable weights.

Default:

```python
SIMILARITY_WEIGHTS = {
    "population": 0.25,
    "clinical": 0.20,
    "comparator": 0.15,
    "economic": 0.15,
    "implementation": 0.10,
    "duration": 0.05,
    "evidence_maturity": 0.10,
}
```

Make these configurable.

Do not hide them inside opaque logic.

---

# 22. PRECEDENT OUTPUT

Return the top 3–5 historical cases.

Each precedent should include:

```text
rank
case_id
asset_name
recommendation_class
structured_similarity
semantic_relevance
source_quality
final_retrieval_score
feature_similarity
matching_features
differences
historical_restrictions
source_references
```

Feature similarity should expose the component scores.

Example:

```json
"feature_similarity": {
  "population": 0.91,
  "clinical": 0.84,
  "comparator": 0.62,
  "economic": 0.77,
  "implementation": 0.88,
  "treatment_duration": 0.90,
  "evidence_maturity": 0.55
}
```

The numbers must be calculated by the implementation.

Do not fabricate demo values.

---

# 23. MATCHING FEATURES

Generate explainable matching features.

Examples:

```text
Adult obesity population
Comparable weight-loss outcome
Similar treatment pathway
Specialist-service delivery
Similar stopping-rule structure
Comparable economic uncertainty
```

These should be derived from the actual compared fields.

---

# 24. DIFFERENCES

Explicitly identify important differences.

Examples:

```text
Different comparator
Less mature durability evidence
Different mechanism
No cardiovascular outcome evidence
Different treatment duration
Different service requirement
```

Do not make differences up.

Only report differences supported by the compared data.

---

# 25. FOCUSED QUERY BUILDER

Do NOT issue one generic query for every asset.

Generate focused queries based on:

* populated fields
* missing fields
* uncertain assumptions
* top precedent differences
* HTA-relevant risks

Support query types such as:

```text
precedent
durability
restriction
economic
comparator
implementation
safety
treatment_duration
stopping_rule
```

---

# 26. REQUIRED RETRIEVAL TOPICS

The query builder should be capable of generating searches around:

```text
weight regain
treatment discontinuation
treatment duration
stopping rules
response thresholds
specialist weight-management service
comparator relevance
indirect treatment comparison
ICER uncertainty
economic modelling assumptions
long-term safety
cardiovascular outcomes
```

Only generate queries relevant to the asset.

---

# 27. VECTOR RETRIEVAL

Embed evidence chunks during indexing.

Embed retrieval queries at runtime.

Perform LanceDB vector search.

Return:

* chunk
* score
* provenance
* case ID
* metadata

Do not expose raw embeddings in the EvidencePacket unless explicitly required.

---

# 28. KEYWORD / FTS RETRIEVAL

Use LanceDB full-text/BM25 search.

This is especially important for exact terminology and numbers.

Support searches involving terms such as:

```text
ICER
BMI
5% weight loss
2 years
stopping rule
weight regain
specialist service
treatment duration
```

Keyword retrieval should complement semantic retrieval.

---

# 29. HYBRID RETRIEVAL

Use LanceDB native hybrid search if supported by the installed version.

If native hybrid functionality is unavailable or unreliable:

```text
Vector results
      +
FTS results
      ↓
Python fusion
```

Do NOT make Workstream 2 fail solely because native hybrid APIs differ between LanceDB versions.

The fallback must be tested.

---

# 30. RETRIEVAL FILTERS

Evidence searches should support filters such as:

```text
therapy_area
case_ids
source_roles
stage
is_pre_decision
document_type
```

Use the top structured precedent case IDs to focus evidence retrieval.

Example:

```text
TA875
TA1026
TA664
```

Do not search the entire corpus indiscriminately for every focused query when structured ranking has already identified relevant cases.

---

# 31. RESULT FUSION

If separate vector and FTS searches are used, implement Reciprocal Rank Fusion.

Default:

```python
def rrf_score(result_lists, k=60):
    ...
```

The score should depend on rank, not arbitrary fabricated values.

Make `k` configurable.

---

# 32. SOURCE PRIORITY

Apply source-quality bonuses only after relevance/fusion scoring.

Default starting bonuses:

```text
NICE final guidance       +0.10
NICE committee paper      +0.10
EAG report                +0.08
Economic model            +0.06
Company submission        +0.03
Stakeholder comment       +0.02
```

Make them configurable.

Do not let source bonuses overpower relevance.

Always retain the original source role.

---

# 33. DEDUPLICATION

Deduplicate retrieved passages.

Use:

* chunk ID
* normalized text
* source identity

Do not return the same evidence repeatedly simply because several queries found it.

---

# 34. DIVERSITY

Prevent one case or section from dominating the packet.

Default limits:

```text
Maximum 3 passages per case
Maximum 2 passages per section
Maximum 8 passages total
```

Prefer at least two relevant cases when available.

Prefer coverage across different queries.

---

# 35. EVIDENCE PACKET

Build the final packet only after:

1. asset normalization
2. case retrieval
3. precedent scoring
4. focused query generation
5. evidence retrieval
6. fusion
7. deduplication
8. diversity filtering
9. warning generation
10. provenance validation

The packet must contain:

```text
request_id
created_at
knowledge_base
asset
retrieval_queries
precedents
retrieved_evidence
retrieval_warnings
retrieval_quality
```

---

# 36. RETRIEVED EVIDENCE CONTRACT

Every evidence item should contain:

```json
{
  "rank": 1,
  "chunk_id": "...",
  "case_id": "...",
  "text": "...",
  "source": {
    "source_file": "...",
    "document_id": "...",
    "document_type": "...",
    "source_role": "...",
    "section": "...",
    "page_start": 42,
    "page_end": 42
  },
  "retrieval": {
    "score": 0.91,
    "methods": [
      "vector",
      "keyword",
      "hybrid"
    ],
    "queries": [],
    "fusion_method": "..."
  },
  "driver_tags": []
}
```

Do not return evidence without provenance.

---

# 37. WARNINGS

Warnings are part of the contract.

Generate deterministic warnings for missing or risky information.

Support warning categories such as:

```text
MISSING_ACTIVE_COMPARATOR
LIMITED_DURABILITY
MISSING_CARDIOVASCULAR_DATA
UNVALIDATED_ICER
MISSING_STOPPING_RULE
MISSING_SPECIALIST_SERVICE_REQUIREMENT
NO_RELEVANT_PASSAGES
CLASSIFICATION_CONFLICT
POST_DECISION_CONTENT_EXCLUDED
```

Warnings must reflect actual data conditions.

Do not generate warnings just to make the demo look realistic.

---

# 38. RETRIEVAL QUALITY

Return measurable retrieval metadata.

At minimum:

```json
{
  "cases_returned": 3,
  "passages_returned": 8,
  "case_diversity_applied": true,
  "deduplication_applied": true,
  "provenance_complete": true,
  "hybrid_search_status": "complete"
}
```

Use actual values.

---

# 39. MOCK RETRIEVAL STORE

Create fixtures so Workstream 2 can run without the real ingestion pipeline.

Minimum fixture set:

```text
3 historical appraisals
20+ evidence chunks
1 theoretical asset
multiple source roles
multiple sections
one committee bundle
one duplicate
one redacted/low-quality example
one conflict
one post-decision example
```

The mock store must use the SAME retrieval interface as LanceDB.

---

# 40. REAL INGESTION ADAPTER

Do not couple retrieval to current ingestion internals.

The ingestion side should eventually publish canonical:

```text
appraisal_cases
evidence_chunks
```

Retrieval should consume these contracts.

When real ingestion replaces fixtures:

```text
retrieval code must remain unchanged
```

Only the data publisher/configuration should change.

---

# 41. TESTING — UNIT TESTS

Implement tests for:

### Contracts

* all 15 asset fields
* nested fields
* null handling
* invalid types
* EvidencePacket validation

### Similarity

* numeric similarity
* Boolean similarity
* set/Jaccard similarity
* category similarity
* missing values
* weighted score

### Query builder

* relevant queries generated
* irrelevant queries omitted
* missing fields trigger useful queries

### Fusion

* RRF ranking
* duplicate handling
* deterministic ordering

### Diversity

* max per case
* max per section
* total passage limit

### Provenance

* source file
* document ID
* page
* case ID
* chunk ID

### Warnings

* missing ICER
* missing stopping rule
* missing durability information
* no evidence
* classification conflict
* post-decision exclusion

---

# 42. LANCEDB INTEGRATION TESTS

Using a temporary test database:

1. Create LanceDB.
2. Create `appraisal_cases`.
3. Create `evidence_chunks`.
4. Generate embeddings.
5. Create vector index.
6. Create FTS index.
7. Verify metadata filters.
8. Run vector search.
9. Run keyword search.
10. Run hybrid search.
11. Verify fallback search.
12. Verify case filtering.
13. Verify source-role filtering.
14. Verify pre-decision filtering.
15. Verify deterministic rebuild.

Tests must not depend on an already-existing local database.

---

# 43. RETRIEVAL EVALUATION

Create 5–10 labelled retrieval questions.

At minimum cover:

```text
Which cases discuss weight regain?
Which cases use a stopping rule?
Which cases require specialist services?
Which committee discussions mention treatment duration?
Which passages discuss ICER uncertainty?
Which evidence discusses comparator relevance?
Which evidence discusses safety?
```

Each labelled question should specify expected:

```text
case IDs
chunk IDs
allowed source roles
allowed stages
```

Measure:

```text
Recall@5
Recall@10
Precision@5
citation coverage
case diversity
duplicate rate
leakage violations
```

Prioritize Recall@5 for critical HTA evidence.

---

# 44. BASELINE COMPARISON

Keep the existing retrieval implementation as a baseline if present.

Compare:

```text
Existing page-level retrieval
vs
LanceDB vector retrieval
vs
LanceDB FTS retrieval
vs
hybrid retrieval
vs
hybrid + application-level fusion/diversity
```

Do not remove the baseline merely because the new implementation exists.

---

# 45. END-TO-END ORCHESTRATOR

Implement a deterministic function approximately equivalent to:

```python
def retrieve_evidence(asset, store):
    ...
```

Flow:

```text
normalize asset
      ↓
find broad candidate cases
      ↓
calculate structured similarity
      ↓
select top 3–5 cases
      ↓
generate focused queries
      ↓
retrieve evidence for those cases
      ↓
vector + FTS/hybrid
      ↓
fuse
      ↓
deduplicate
      ↓
source priority
      ↓
diversity
      ↓
warnings
      ↓
provenance validation
      ↓
EvidencePacket
```

Keep this deterministic.

An LLM may optionally help generate query wording, but it must NOT perform unconstrained database retrieval or determine the final ranking.

---

# 46. IMMUTABILITY / DOWNSTREAM BOUNDARY

The EvidencePacket is a handoff object.

Workstream 3 may READ:

```text
asset
precedents
retrieved_evidence
retrieval_warnings
```

It must NOT mutate:

```text
source
citations
retrieved evidence
retrieval scores
```

If reasoning creates an interpretation, it belongs in a separate reasoning output.

Do not put reasoning conclusions inside EvidencePacket.

---

# 47. ONLINE VERIFICATION

Do not make web access a requirement for Workstream 2.

The primary source is:

```text
local LanceDB corpus
```

If online verification already exists in the project, keep it optional.

Do not replace local evidence with online results.

If online evidence conflicts with local evidence:

```text
preserve both
+
create conflict warning
```

Never silently overwrite local evidence.

---

# 48. CLI / DEMO

Provide a simple reproducible path to:

```text
build index
↓
load example asset
↓
retrieve evidence
↓
validate EvidencePacket
↓
write JSON
```

For example:

```text
python scripts/build_lancedb_index.py
```

and an appropriate retrieval/demo command using the repository's conventions.

The exact commands should be documented after inspecting the project.

---

# 49. EXAMPLE OUTPUT

Produce at least one real generated packet from the fixture data.

It must demonstrate:

* theoretical asset
* top precedents
* feature similarity
* matching features
* differences
* retrieval queries
* retrieved passages
* provenance
* retrieval methods
* warnings
* quality metadata

Do NOT copy hard-coded example scores into production code.

The example JSON must be generated by the actual pipeline.

---

# 50. DOCUMENTATION

Add concise documentation explaining:

1. Workstream 2 architecture.
2. LanceDB schema.
3. Retrieval interface.
4. Similarity calculation.
5. Hybrid retrieval.
6. RRF fallback.
7. Source prioritization.
8. Diversity rules.
9. EvidencePacket contract.
10. Mock → real ingestion replacement process.
11. How to build the index.
12. How to run retrieval.
13. How to run tests.

---

# 51. DEFINITION OF DONE

Workstream 2 is NOT complete until ALL of these are true:

* [ ] LanceDB opens from a configured local path.
* [ ] `appraisal_cases` exists.
* [ ] `evidence_chunks` exists.
* [ ] Vector embeddings are generated.
* [ ] Vector search works.
* [ ] FTS/BM25 search works.
* [ ] Native hybrid search works OR tested Python fallback works.
* [ ] Metadata filtering works.
* [ ] Case-level similarity works.
* [ ] Top 3–5 precedents are returned.
* [ ] Feature-level similarity is explainable.
* [ ] Matching features are returned.
* [ ] Differences are returned.
* [ ] Focused queries are generated.
* [ ] Evidence retrieval is restricted to relevant cases.
* [ ] Source roles remain visible.
* [ ] Duplicate passages are removed.
* [ ] Diversity limits are enforced.
* [ ] Post-decision leakage controls work.
* [ ] Every passage has provenance.
* [ ] Missing values remain explicit.
* [ ] Retrieval warnings are generated.
* [ ] EvidencePacket validates with Pydantic.
* [ ] EvidencePacket serializes to JSON.
* [ ] MockRetrievalStore works.
* [ ] LanceRetrievalStore works.
* [ ] Retrieval does not depend on raw PDFs/JSONL.
* [ ] Real ingestion can later replace fixtures without retrieval-code changes.
* [ ] Example EvidencePacket is generated.
* [ ] Unit tests pass.
* [ ] Integration tests pass.
* [ ] Retrieval evaluation runs.
* [ ] Existing project tests still pass.

---

# 52. IMPORTANT IMPLEMENTATION RULES

Do NOT:

* rebuild the whole repository
* create a second architecture
* bypass existing schemas
* hard-code retrieval results
* hard-code similarity scores
* invent missing clinical/economic information
* use an LLM as the database
* let downstream agents access LanceDB
* silently discard conflicting evidence
* silently use post-decision evidence
* over-filter cases because one field is missing
* remove the mock retrieval path
* make ingestion a dependency for testing retrieval

DO:

* inspect first
* reuse existing code
* implement incrementally
* keep contracts stable
* keep retrieval deterministic
* preserve provenance
* expose explainable scores
* test every major component
* keep LanceDB behind an adapter
* make the ingestion pipeline a plug-in
* generate the final EvidencePacket from actual retrieval results

---

# 53. FINAL VALIDATION

After implementation:

1. Run formatting/linting if configured.
2. Run all Workstream 2 tests.
3. Run the complete existing test suite.
4. Build the fixture LanceDB database from scratch.
5. Generate embeddings.
6. Run vector retrieval.
7. Run FTS retrieval.
8. Run hybrid retrieval.
9. Run fallback retrieval if applicable.
10. Run the labelled retrieval evaluation.
11. Generate an EvidencePacket.
12. Validate the packet.
13. Serialize it to JSON.
14. Confirm all 15 asset parameters are represented.
15. Confirm unavailable fields remain `null/not_available`.
16. Confirm every retrieved passage has provenance.
17. Confirm post-decision leakage controls.
18. Rebuild the index and verify deterministic IDs.
19. Modify one fixture and verify only affected retrieval rows change.
20. Confirm the mock and real stores expose the same interface.

---

# 54. FINAL RESPONSE REQUIRED FROM YOU

When implementation is finished, report:

```text
WORKSTREAM 2 STATUS: COMPLETE / BLOCKED

Implemented:
- ...

Files created/modified:
- ...

EvidencePacket:
- Valid / Invalid

LanceDB:
- Case table: PASS/FAIL
- Evidence table: PASS/FAIL
- Vector search: PASS/FAIL
- FTS search: PASS/FAIL
- Hybrid search: PASS/FAIL
- Fallback: PASS/FAIL

Retrieval:
- Precedent ranking: PASS/FAIL
- Feature similarity: PASS/FAIL
- Query builder: PASS/FAIL
- Fusion: PASS/FAIL
- Diversity: PASS/FAIL
- Provenance: PASS/FAIL
- Leakage controls: PASS/FAIL

Tests:
- Workstream 2 tests: X passed / Y failed
- Full suite: X passed / Y failed

Integration:
- Mock ingestion: PASS/FAIL
- Real ingestion interface: READY/NOT READY

Known limitations:
- ...

Next dependency:
- ...
```

Do not claim completion if any Definition-of-Done item is failing.

If something is blocked by the unfinished ingestion pipeline, implement the mock/canonical interface and clearly identify the exact integration point rather than blocking the entire retrieval workstream.
