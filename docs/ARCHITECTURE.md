# Architecture note

## Architecture
```
query → validate + redact → retrieve (TF-IDF) → member scoping → [empty? refuse]
      → LLM ⇄ tools (max 3 rounds) → parse + schema validate → [invalid? repair ×2]
      → verify each claim against its source → confidence → JSON
```
Entry points: CLI and an HTTP API (`POST /ask` with a shared API key, `GET /health`).

## Prompt and reasoning design
A single bounded tool-calling loop, not a multi-agent system: the task needs one decision (which tool, if any) and one synthesis. The model returns **claims** (text, source_id, quote) rather than prose, so grounding is checkable. The service, not the model, assembles the answer, status and confidence. Prompt changes: `PROMPTS.md`.

## Chunking
Split on `##` sections, then pack whole sentences up to 90 words with 1 sentence overlap. Corpus sections are 15–50 words, so each chunk is one coherent topic; 90 words (~120 tokens) leaves room for longer sections while keeping citations precise. Title and section are indexed with the text so patient identity survives. Over-long sentences are hard-split. Large documents: they are chunked the same way, only top-k chunks within a 1,500-word budget reach the model, so document length does not drive prompt size. Whole-document tasks (full chart summary) would need map-reduce per section, which is not built. These values are reasoned defaults, not tuned on a large set.

## Grounding and guardrails
1. Only retrieved chunks and tool results are given to the model; empty retrieval refuses without a model call.
2. Each claim is rejected unless: source was supplied; quote is verbatim in it; numbers/codes appear in the quote; negation agrees; ≥60% of claim terms appear in the quote.
3. Removed claims make the answer `partial`; none left makes it `refused`.
4. A named member excludes other members' chunks.
5. `confidence = 0.6 × share of claims passing + 0.4 × query-term coverage by evidence` (tool answers have a floor; partial is capped at 0.59). It is a triage heuristic, **not a calibrated probability**.

| Failure | Control |
|---|---|
| Malformed / extra-field JSON | Strict schema, 2 repairs, then `error` |
| Truncated output | Detect `finish_reason=length`, ask for shorter reply |
| 429 / 5xx / timeout | Exponential backoff, honours `Retry-After`, 4 attempts; 4xx not retried |
| Tool timeout / bad arguments | Timeout, 1 retry, recorded, forces review |
| Empty retrieval / bad input | Structured refusal / error |

## Human in the loop
- **Before any diagnosis or HCC code reaches a chart or payer submission:** a certified coder confirms MEAT support against the source note, because a wrong code means compliance and repayment exposure and the system cannot judge clinical meaning.
- **Any response with `needs_human_review=true`.** `false` means only that automated checks passed, not that it may be auto-submitted.
- **Corpus and policy updates** need owner approval, since stale policy produces well-cited wrong answers.

## PHI/PII (if real data)
Data here is synthetic. Code redacts SSN, email, phone, labelled MRN and DOB by regex; it does **not** catch names, addresses, all dates or member IDs, so it is not HIPAA de-identification. Required: BAA with the model provider and zero/limited retention; validated de-identification or an approved in-boundary model; minimum-necessary retrieval; per-user, per-patient access control; encryption in transit and at rest; audit logs without PHI (current logs hold only status and metrics, plus validation error text); retention and deletion rules. Note the JSON response echoes query and quotes, so it is itself PHI.

## Evaluation
10 cases: 5 document answers, 2 tool answers, 3 refusals (off-topic, unsupported clinical, cross-patient). Checks status, citation source, tool use, required and forbidden text. Offline result: **10/10** (`eval_results.md`); 33 tests cover failure paths. Caveats: cases and thresholds were written by the same author against this corpus, and the offline provider is extractive, so this is a regression check, not an accuracy claim. Run with `LLM_PROVIDER=openai` and report those numbers separately.

## Cost, latency, scale
Offline estimates (characters/4): about 650 input and 50 output tokens for a single-call query, about 1,500 input for a tool query. At an assumed $0.40/$1.60 per 1M tokens (gpt-4.1-mini; verify current price) that is roughly $0.0003–0.0007 per query, so 5,000/day is about $2–4/day. Offline latency is milliseconds and says nothing about a real model; expect seconds and measure p50/p95 live. A tool timeout costs 2 × 2 s. Most input is the injected schema and prompt, so use prompt caching or native structured output.

At thousands of documents per day: the index is rebuilt on each start and search is linear, so move to a persistent vector/hybrid index with incremental ingestion and metadata filters, queue work with bounded concurrency and rate limiting, use batch processing for offline jobs, and reuse one tool thread pool.

## Known limitations
- Lexical retrieval: "What medication was started for patient A?" is refused although the note answers it (safe failure, still a miss).
- A verbatim, true quote can still fail to answer the question; negation and overlap checks are crude.
- The confidence score can be 1.0 for a weak answer.
- Member scoping relies on the ID being in the query and title; queries without an ID can mix patients.
- Tool timeout abandons, but cannot kill, the worker thread.
- Mock tools and ICD table cover a handful of records.

## Productionizing inside RAAPID
Authenticated API in a private network; persistent hybrid index with versioned corpus; real eligibility and terminology services; coder review queue that stores decisions as eval data; CI gate on evals for every prompt or model change; tracing and dashboards (refusal, repair, tool-failure, override rates, cost); pinned model versions, feature flags and rollback.
