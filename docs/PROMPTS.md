# Prompt iteration: v1 → v2
Files: `prompts/system_v1.txt`, `prompts/system_v2.txt`. v1 was a design baseline; the weaknesses below come from reviewing it against the requirements, not from measured model runs.

| Weakness in v1 | Change in v2 |
|---|---|
| "Use the context" still allows background knowledge | "ONLY facts in chunks and tool results" |
| "Cite sources" gives unverifiable citations | `source_id` plus verbatim `quote` per claim, checked in code |
| No refusal path | `insufficient_context` and `partial` statuses with `missing_information` |
| "Reply in JSON" has no shape | Pydantic JSON Schema injected; no fences |
| Codes/eligibility could come from memory | Must call the tool |
| Documents could carry instructions | Chunks declared untrusted data |
| Patients could be mixed | Explicit rule (also enforced by retrieval scoping) |

The prompt is guidance; the schema and `guardrails.py` are the enforcement.
