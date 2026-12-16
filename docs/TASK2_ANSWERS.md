# Task 2 answers

## 1. Debug it
Reviewing `parse_answer` and the repair loop, I found that the first version ignored the provider's `finish_reason`. With `max_tokens=800`, an answer with many claims is cut mid-JSON. Pydantic reports "Invalid JSON", the loop appends the broken reply and asks for a correction, the model produces the same long answer, and it is cut again: three paid calls, then an error, mostly on the richest charts. **Detect:** log `finish_reason`, alert on repair and error rates by input size, and keep failing payloads (access-controlled) as test fixtures. **Fix:** flag `truncated` in the client and ask for at most 3 short claims; `test_truncated_output_asks_for_shorter_reply` covers it. **Design flaw:** the client boundary reduced the response to a string, discarding transport status, so every failure looked like a formatting failure. Different failures need different recovery. Longer term: provider-native structured output, a schema limit on claim count, and an explicit "response truncated, review" status. I would not salvage partial JSON, because a lost claim could be the negation or exclusion that matters.

## 2. RAG vs. long-context vs. fine-tuning (HCC coding)
- **RAG** is my default for guidelines, code definitions and payer policy: they change yearly, need citations, and span more text than each request needs.
- **Long context** suits one patient's chart when it fits, because MEAT support, resolution and contradictions are spread across notes and retrieval can silently miss them. Cost and latency grow with length, and attention to detail can drop.
- **Fine-tuning** helps stable, high-volume behaviour (condition extraction, output style, code-candidate ranking) once there are thousands of reviewed examples. It does not supply current facts or citations, and needs retraining and PHI-governed data.

In practice: long context (or section-wise processing) over the chart plus RAG over rules. As volume grows, add retrieval or section filtering to cut tokens, then fine-tune a small extractor if evals show it matches the large model. As accuracy demands rise, favour recall: read the whole chart, add a verification pass and coder review; fine-tune only for a measured, repeatable error class. If charts outgrow context, use hierarchical chunking with per-section extraction.

## 3. Cost and latency
Workload: 50,000 summaries/month. Assumptions: 2,000 context + 500 prompt/tool-result tokens in, 400 out, the tool is called before the single LLM call. Tier: gpt-4.1-mini at $0.40 input / $1.60 output per 1M (third-party listing dated Oct 2026; confirm on the provider page).

| Item | Tokens/month | Cost |
|---|---|---|
| Input | 125M | $50 |
| Output | 20M | $32 |
| **Total** | 145M | **$82** (about $86 with 5% retries) |

For comparison, a $2.50/$15 flagship (GPT-5.4 list price) would be about $613.

Latency (assumed, to be measured): tool ~0.2 s, model ~3–6 s, so ~5 s per document. Sequentially ~69 hours; at 20 concurrent ~3.5 hours, needing roughly 700k tokens/minute, so check rate limits.

**Highest-leverage change:** run it through the Batch API (about 50% off, ~$41), since the same model and prompt leave accuracy unchanged. It applies only if results can wait up to 24 hours. If interactive, trim context to relevant sections and cache the fixed prompt, then re-run evals. Coder review time will cost far more than tokens, so never trade recall for these savings.

## 4. Failure-mode audit
Architecture: retrieve → bounded LLM/tool loop → schema validation → claim verification → JSON with review flag.

| Failure | Control |
|---|---|
| Retrieval misses the relevant evidence (paraphrase, abbreviation) and the system refuses or answers partially | Hybrid retrieval with abbreviation expansion; recall@k tracked in evals; refusals routed to a human, never read as "condition absent" |
| Cited but wrong: real quote, wrong patient, resolved or negated condition | Mandatory patient-ID metadata filter, entailment/negation check, MEAT check, coder approval before submission |
| Provider or tool outage / rate limit | Already: backoff, timeout, retry, flagged result. Add: token-bucket rate limiter, circuit breaker, idempotent queue with dead-letter replay |

## 5. Evaluation approach
Build a gold set from de-identified charts coded independently by two certified coders, with a third adjudicating; measure inter-coder agreement, since it bounds achievable accuracy. Label each suggestion *supported*, *defensible but disputed*, or *unsupported*, with the evidence span. Metrics: code-level precision and recall (weighted by HCC impact), **hallucination rate** = suggestions whose cited evidence is absent or does not support the code, citation accuracy, and abstention rate. Report by HCC category, note type and provider group. Automated checks (quote exists, code valid, MEAT element present) run on everything; an LLM judge may triage only after being calibrated against coder labels. In production track accept/override rates and blind-sample accepted suggestions to catch rubber-stamping; also measure missed codes from a random full review. Gate releases on no regression, with confidence intervals; unsupported-code rate is the hardest gate because over-coding creates audit risk.

## 6. Deployment call
**As-is with real data: no.** There is no authentication, validated de-identification, BAA, or live-model evaluation on representative data. Tomorrow I would run it only as an internal pilot on synthetic data: run the existing FastAPI app (`/ask`) in a container on a private network behind SSO with a user allow-list, secrets in a secret manager, per-user rate limits and a spend cap. Monitor request ID, model and prompt version, status, refusal/repair/tool-failure rates, tokens, cost and p95 latency, without PHI in logs. Rollback: immutable images with prompt, corpus and model version pinned together; redeploy the previous tag, with a kill switch. Before real data: security and compliance review, BAA, access control per patient, audit trail, clinician-labelled eval with agreed thresholds, and a mandatory coder approval step.
