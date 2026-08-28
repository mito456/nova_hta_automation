# TASK — CONSOLIDATE AND INTEGRATE WORKSTREAM 2 + WORKSTREAM 3

You are working inside the existing HTA Nova Nordisk hackathon repository.

The repository already contains:
- Workstream 1 / ingestion and processing
- Workstream 2 / LanceDB retrieval
- Workstream 3 / reasoning
- tests
- schemas
- scripts
- generated data artifacts

The functionality already implemented must be PRESERVED.

Your job is to reorganize the repository and connect WS1 → WS2 → WS3 into ONE clean, runnable end-to-end pipeline.

DO NOT rebuild the project from scratch.
DO NOT redesign the existing architecture unnecessarily.
DO NOT delete working functionality.
DO NOT replace real retrieval with mocks.
DO NOT hard-code outputs.

---

# 1. FIRST — INSPECT EVERYTHING

Before changing anything:

1. Inspect the complete repository tree.
2. Inspect git status and current branch.
3. Inspect README.
4. Inspect ingestion modules.
5. Inspect processing/extraction modules.
6. Inspect schemas.
7. Inspect Workstream 2 retrieval modules.
8. Inspect LanceDB setup/materialization code.
9. Inspect Workstream 3 modules.
10. Inspect all tests.
11. Inspect scripts.
12. Identify duplicate or misplaced files.
13. Identify all current entry points.
14. Identify all imports between workstreams.
15. Identify broken/absolute/relative paths.
16. Identify generated artifacts that should NOT be committed.
17. Identify configuration/environment variables.

Create an internal dependency map before modifying code:

INGESTION
  ↓
PROCESSING
  ↓
CANONICAL DATA
  ↓
LANCEDB INDEX
  ↓
RETRIEVAL
  ↓
EVIDENCE PACKET
  ↓
WORKSTREAM 3 REASONING
  ↓
REASONING OUTPUT

---

# 2. TARGET REPOSITORY STRUCTURE

Reorganize the repository into a clean structure similar to:

```text
hta_predictor/
│
├── ingestion/
│   ├── __init__.py
│   ├── scanner.py
│   ├── extraction.py
│   ├── classification.py
│   ├── verification.py
│   └── ...
│
├── processing/
│   ├── __init__.py
│   ├── normalisation.py
│   ├── materialization.py
│   ├── chunking.py
│   └── ...
│
├── retrieval/
│   ├── __init__.py
│   ├── contracts.py
│   ├── models.py
│   ├── normalisation.py
│   ├── similarity.py
│   ├── query_builder.py
│   ├── fusion.py
│   ├── diversity.py
│   ├── lancedb_store.py
│   ├── lancedb_setup.py
│   ├── packet_builder.py
│   └── orchestrator.py
│
├── reasoning/
│   ├── __init__.py
│   ├── agent.py
│   ├── llm_agent.py
│   ├── mock.py
│   ├── precedent.py
│   ├── prompts.py
│   └── schema.py
│
├── schemas/
│   ├── __init__.py
│   ├── asset.py
│   ├── evidence.py
│   ├── evidence_packet.py
│   └── reasoning_output.py
│
├── pipeline/
│   ├── __init__.py
│   └── orchestrator.py
│
├── scripts/
│   ├── ingest.py
│   ├── build_lancedb_index.py
│   ├── retrieve.py
│   ├── run_reasoning.py
│   └── run_pipeline.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── canonical/
│   └── lancedb/
│       ├── appraisal_cases.lance/
│       └── evidence_chunks.lance/
│
├── tests/
│   ├── ingestion/
│   ├── processing/
│   ├── retrieval/
│   ├── reasoning/
│   └── integration/
│
├── examples/
│   ├── asset_input.json
│   └── ...
│
├── reports/
│
├── README.md
├── pyproject.toml
└── .env.example
Adapt this structure to the actual repository.

DO NOT blindly create duplicate modules if equivalent modules already exist.

3. IMPORTANT DATA ORGANIZATION RULE

Separate SOURCE DATA from GENERATED DATA.

Use:

data/raw/

for original input material.

Use:

data/processed/

for extraction/classification/verification artifacts.

Use:

data/canonical/

for normalized canonical records consumed by retrieval.

Use:

data/lancedb/

for LanceDB databases.

Do NOT scatter LanceDB databases throughout the repository.

There must be ONE canonical LanceDB location/configuration.

The path must remain configurable.

4. DO NOT COMMIT LARGE GENERATED DATABASES UNLESS CURRENT PROJECT POLICY REQUIRES IT

Inspect .gitignore.

Add appropriate ignores for:

*.lance/
data/lancedb*/

ONLY if the project does not intentionally version the database.

Do not delete an existing database from the user's machine.

Do not delete source data.

5. WORKSTREAM 1 / INGESTION

Preserve the existing ingestion implementation.

Organize all ingestion responsibilities together:

ingestion/

Ingestion is responsible for:

source discovery
document scanning
extraction
classification
verification
provenance generation
canonical artifact production

Do NOT make retrieval directly parse PDFs.

Do NOT make reasoning directly access ingestion files.

6. PROCESSING LAYER

Create a clean processing boundary between ingestion and retrieval.

Processing converts ingestion outputs into canonical retrieval records.

The canonical output should represent:

appraisal_cases
evidence_chunks

This is the handoff into Workstream 2.

The processing layer should be deterministic.

7. CANONICAL CONTRACT

The retrieval layer must consume canonical data rather than arbitrary ingestion files.

Canonical case:

AppraisalCase

Canonical evidence:

EvidenceChunk

Every evidence chunk must preserve:

chunk_id
case_id
text
source_file
document_id
document_type
source_role
section
page_start
page_end
stage
is_pre_decision
quality metadata
conflict status
redaction status
OCR status
knowledge base version

Do not lose provenance during reorganization.

8. THE 15 ASSET PARAMETERS ARE A HARD CONTRACT

The theoretical asset input must continue supporting:

Development phase
Mechanism
Target population
BMI threshold
Comorbidities
Comparator
Mean weight loss
Trial follow-up
Safety profile
Treatment duration
Weight-regain assumption
Annual price / price range
ICER
Specialist-service requirement
Stopping rule

Missing information must remain explicit.

Never invent missing values.

9. WORKSTREAM 2

Keep all retrieval functionality together.

Workstream 2 owns:

canonical data
      ↓
LanceDB
      ↓
precedent ranking
      ↓
focused queries
      ↓
vector retrieval
      ↓
FTS retrieval
      ↓
hybrid/fusion
      ↓
deduplication
      ↓
diversity
      ↓
EvidencePacket

The public output remains:

EvidencePacket

Do not rename the contract merely for organization.

10. LANCEDB

There must be ONE clear LanceDB adapter.

All LanceDB access must go through:

retrieval/lancedb_store.py

and setup/index construction through:

retrieval/lancedb_setup.py

No other module should directly open LanceDB.

Do not allow Workstream 3 to query LanceDB.

11. LANCEDB TABLES

Keep exactly these logical tables:

appraisal_cases
evidence_chunks

Both must use the canonical schema.

All vector columns must have consistent dimensions and numeric types.

All nullable/list fields must use Arrow-safe consistent types.

Avoid mixed Python objects inside LanceDB columns.

Do not store arbitrary dictionaries in columns unless explicitly serialized or represented using a supported Arrow structure.

12. FIX THE EXISTING LANCEDB/ARROW ISSUE

The repository previously produced:

StringArray data should contain 2 buffers only
left: 1
right: 2

during:

table.to_arrow()

Do NOT ignore this.

After reorganizing, ensure the LanceDB implementation can:

Build a fresh database.
Open the database.
Read appraisal_cases.
Read evidence_chunks.
Run vector search.
Run keyword/FTS search.
Run hybrid retrieval/fallback.
Return normal Python objects safely.

Add a regression test for the Arrow failure.

13. WORKSTREAM 3

Organize all Workstream 3 code under:

reasoning/

Workstream 3 consumes ONLY:

EvidencePacket

It must not:

read PDFs
read raw JSONL
access LanceDB
access ingestion artifacts
independently retrieve evidence

The interface should remain:

EvidencePacket
      ↓
ReasoningAgent
      ↓
ReasoningOutput
14. WORKSTREAM 3 OUTPUT

Preserve the existing reasoning schema.

The output should remain validated by Pydantic.

Do not change existing reasoning semantics just to reorganize folders.

The reasoning agent must continue supporting:

deterministic precedent comparison
LLM reasoning
mock reasoning
structured output
Grok/xAI integration if already implemented
inference status
preliminary recommendation
uncertainty
read-only EvidencePacket boundary
15. CREATE ONE PIPELINE ORCHESTRATOR

Create:

pipeline/orchestrator.py

This becomes the main integration point.

It should conceptually implement:

def run_pipeline(asset_input):
    ingestion_result = ...
    canonical_data = ...
    retrieval_packet = ...
    reasoning_output = ...
    return ...

However, do NOT force ingestion to execute every time if the user is testing retrieval/reasoning against an existing knowledge base.

Support modes:

ingest_and_run
retrieve_and_run
reasoning_only

or an equivalent clean interface.

16. PIPELINE DEPENDENCY GRAPH

The final architecture must be:

                   ┌──────────────┐
                   │ Company Input│
                   └──────┬───────┘
                          ↓
                  ┌───────────────┐
                  │   Ingestion   │
                  └───────┬───────┘
                          ↓
                  ┌───────────────┐
                  │   Processing  │
                  └───────┬───────┘
                          ↓
                ┌────────────────────┐
                │ Canonical Evidence │
                └─────────┬──────────┘
                          ↓
                  ┌───────────────┐
                  │    LanceDB    │
                  └───────┬───────┘
                          ↓
                  ┌───────────────┐
                  │   Retrieval   │
                  └───────┬───────┘
                          ↓
                 ┌─────────────────┐
                 │ EvidencePacket  │
                 └────────┬────────┘
                          ↓
                  ┌───────────────┐
                  │   Reasoning   │
                  └───────┬───────┘
                          ↓
                 ┌─────────────────┐
                 │ ReasoningOutput │
                 └─────────────────┘

No backwards dependencies.

17. IMPORT RULES

Use package imports.

Avoid:

sys.path.append(...)

Avoid imports depending on the current working directory.

Avoid:

from scripts.foo import ...

for core functionality.

Scripts should call package APIs.

18. CONFIGURATION

Centralize configuration.

Support:

LANCEDB_PATH
EMBEDDING_MODEL
KNOWLEDGE_BASE_VERSION
GROK_MODEL
XAI_API_KEY

and any existing project variables.

Keep secrets out of source code.

Update .env.example.

Do not overwrite an existing .env.

19. ENTRY POINT

Create one obvious command for the complete pipeline.

For example:

python scripts/run_pipeline.py --asset examples/asset_input.json

It should:

Load asset.
Validate asset.
Locate canonical knowledge base.
Retrieve evidence.
Build EvidencePacket.
Validate EvidencePacket.
Pass packet to Workstream 3.
Generate ReasoningOutput.
Validate ReasoningOutput.
Write final JSON output.

Do not hard-code results.

20. RETRIEVAL-ONLY MODE

Also provide:

python scripts/run_pipeline.py --mode retrieve --asset examples/asset_input.json

Output:

EvidencePacket

This allows WS2 testing independently.

21. REASONING-ONLY MODE

Support:

python scripts/run_pipeline.py --mode reasoning --packet <packet.json>

This allows WS3 testing independently.

The reasoning module must not care where the EvidencePacket originally came from.

22. TEST STRUCTURE

Reorganize tests to mirror the package:

tests/
├── ingestion/
├── processing/
├── retrieval/
├── reasoning/
└── integration/

Do not weaken tests.

Move tests rather than duplicating them.

Update imports accordingly.

23. REQUIRED INTEGRATION TEST

Create one genuine end-to-end test:

asset fixture
    ↓
canonical knowledge base
    ↓
LanceDB
    ↓
retrieval
    ↓
EvidencePacket
    ↓
Workstream 3
    ↓
ReasoningOutput

Validate every boundary.

24. REAL DATA TEST

Use the existing canonical data where possible.

The integration test must prove:

5 appraisal cases
+
real evidence chunks
+
real LanceDB retrieval
+
EvidencePacket
+
Workstream 3 reasoning

Do not replace the test with mocked retrieval unless explicitly marked as a separate unit test.

25. MOCK TESTS

Keep mocks for fast unit tests.

But distinguish:

unit tests

from:

real integration tests

Never allow a mock to silently replace a failed real integration.

26. OUTPUT ORGANIZATION

Generated outputs should go under:

outputs/

or the repository's existing equivalent.

Do not scatter generated JSON across package directories.

Recommended:

outputs/
├── evidence_packets/
├── reasoning_outputs/
└── reports/

Do not move important source code into outputs.

27. SCRIPT ORGANIZATION

Scripts must be thin wrappers.

A script should call:

package function

rather than contain business logic.

For example:

scripts/build_lancedb_index.py

should call the retrieval/indexing package.

28. README

Rewrite the README only after the architecture is working.

Document:

Repository structure.
Installation.
Environment variables.
Ingestion flow.
Processing flow.
LanceDB setup.
Retrieval flow.
EvidencePacket.
Workstream 3.
Complete pipeline.
Test commands.
Example commands.

Use one architecture diagram.

Remove obsolete paths and commands.

Do not leave references to old folder locations.

29. BACKWARD COMPATIBILITY

If an existing public import is used elsewhere:

from hta_predictor.retrieval import ...

preserve it where practical.

If moving modules breaks imports, either:

update all internal imports cleanly, or
add a thin compatibility wrapper.

Do not duplicate implementation.

30. GIT SAFETY

Before moving files:

git status

Do not overwrite unrelated user changes.

Use git-aware moves where appropriate.

Do not reset the repository.

Do not delete untracked files without checking them.

Pay special attention to:

lancedb_appraisal_cases.csv
lancedb_evidence_chunks_all.csv
lancedb_evidence_chunks_sample_20.csv
scripts/view_lancedb_pandas.py

Determine whether these are useful debugging artifacts, generated outputs, or source files.

Do not delete them blindly.

31. IMPORTANT — PRESERVE CURRENT WORK

The following already-working capabilities must remain functional:

ingestion
extraction
classification
verification
canonical materialization
15-field asset contract
LanceDB indexing
vector retrieval
FTS/hybrid retrieval
similarity scoring
focused queries
RRF fusion
diversity
provenance
leakage controls
EvidencePacket
Workstream 3 reasoning
mock reasoning
Grok integration
Pydantic validation

Reorganization must not reduce functionality.

32. TEST AFTER EACH MAJOR MOVE

After reorganizing ingestion:

python -m pytest tests/ingestion -v

After processing:

python -m pytest tests/processing -v

After retrieval:

python -m pytest tests/retrieval -v

After reasoning:

python -m pytest tests/reasoning -v

Then:

python -m pytest tests/integration -v

Finally:

python -m pytest
33. REBUILD LANCEDB FROM SCRATCH

After all paths are fixed:

Remove ONLY the temporary test database:

data/lancedb_test

Then rebuild:

python scripts/build_lancedb_index.py --index data/lancedb_test

Verify:

appraisal_cases
evidence_chunks

are readable.

34. REAL END-TO-END COMMAND

The following must work:

python scripts/run_pipeline.py --asset examples/asset_input.json

It must produce:

outputs/
  evidence_packets/
    ...
  reasoning_outputs/
    ...

with valid JSON.

35. VALIDATION REQUIREMENTS

The final pipeline must demonstrate:

WS1 → Processing → LanceDB → WS2 → EvidencePacket → WS3

No manual copying of files.

No manual transformation between stages.

No hidden scripts.

No hard-coded results.

No direct database access from WS3.

No raw-document access from WS3.

36. FINAL ARCHITECTURE CHECK

Before declaring complete, verify:

Can ingestion be replaced without rewriting retrieval?
Can retrieval be tested without ingestion?
Can reasoning be tested without retrieval?
Can reasoning consume a saved EvidencePacket?
Can retrieval consume canonical data without PDFs?
Can the complete pipeline run from one command?

All answers must be YES.

37. FINAL COMMANDS TO RUN

Run:

python -m pytest

Then:

python scripts/build_lancedb_index.py --index data/lancedb_test

Then:

python scripts/run_pipeline.py --asset examples/asset_input.json

Then validate generated JSON.

38. FINAL REPORT

Return ONLY a concise implementation report containing:

PIPELINE INTEGRATION STATUS: COMPLETE / BLOCKED

Repository:
- reorganized: YES/NO

Ingestion:
- working: YES/NO

Processing:
- working: YES/NO

LanceDB:
- build: PASS/FAIL
- read: PASS/FAIL
- vector retrieval: PASS/FAIL
- FTS retrieval: PASS/FAIL
- hybrid retrieval: PASS/FAIL

Workstream 2:
- EvidencePacket: PASS/FAIL

Workstream 3:
- ReasoningOutput: PASS/FAIL

End-to-end:
- WS1 → WS2 → WS3: PASS/FAIL

Tests:
- passed:
- failed:
- skipped:

Main files moved:
- ...

Main files created:
- ...

Remaining issues:
- ...

Final command:
...

Do not claim COMPLETE if the real end-to-end pipeline does not execute successfully.

The objective is a CLEAN, ORGANIZED, ONE-PIPELINE repository — not merely moving files around.


**One important instruction:** let Codex inspect first and reorganize based on the *actual* repo. Don't force it to create every folder listed above if an equivalent already exists. The key is the final dependency direction:

**Ingestion → Processing → LanceDB → WS2 Retrieval → EvidencePacket → WS3 Reasoning.**

That will give you a much cleaner base for adding the later HTA modules without the current “

