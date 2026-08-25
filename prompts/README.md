# Prompts

Hardened prompts for Milestone 2.5 (classification verification) and Milestone 3
(evidence extraction), derived from a full manual pass over the Semaglutide
corpus (44 docs verified, 58 evidence items extracted at a 100% quote-verification
rate on the second attempt).

They differ from the in-code prompts in `verification_context.py` and
`evidence_extraction.py` by adding the failure modes that actually occurred.

| File | Replaces | Milestone |
|---|---|---|
| `m25_verification.md` | `AUDIT_INSTRUCTIONS` in `hta_predictor/verification_context.py` | 2.5 |
| `m3_extraction.md` | `SYSTEM_PROMPT` in `hta_predictor/evidence_extraction.py` | 3 |

Both are the *system/instruction* half. The per-document context block is still
built by the existing code (`render_context_block`, `build_extraction_prompt`),
which is what keeps page selection deterministic.
