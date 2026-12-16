# Grounded Clinical/Policy QA Micro-Service

CLI and HTTP API service that answers questions **only** from a small mock corpus, cites every claim, calls tools (mock ICD-10 lookup, mock eligibility), and returns schema-validated JSON. When evidence is missing it refuses and flags for human review.

## Problem and objectives
Query unstructured clinical and policy text without inventing facts: grounded retrieval, enforced structure, real tool calls, explicit failure handling, and measurable evaluation.

## Technologies
Python 3.10+, `pydantic` (schemas), `fastapi`/`uvicorn` (API), `pytest`/`httpx` (tests). TF-IDF retrieval and HTTP use the standard library. No framework or vector DB: the corpus is tiny and every step stays visible.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # optional
```

## Two providers
| `LLM_PROVIDER` | What it is |
|---|---|
| `offline` (default) | Deterministic **extractive stand-in, not an LLM**. No key. Exercises the whole pipeline. |
| `openai` | Any OpenAI-compatible chat API. Set `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`. |

For API embeddings set `EMBEDDING_MODEL`, and re-tune `MIN_SCORE` (embedding similarities are on a different scale from TF-IDF).

### Gemini free key
1. Create a key in Google AI Studio.
2. `cp .env.example .env` and paste it after `LLM_API_KEY=`. Never commit `.env`.
3. `python -m rag ask "Is member MBR-1003 coverage active?" -v`
4. `python eval/run_eval.py --delay 15 --out docs/eval_results.md`

Send only synthetic data on a free tier: its data-use terms are not suitable for PHI. `pytest` always uses offline or fake models.

## Run
```bash
python -m rag chunks                                   # inspect chunking
python -m rag ask "Are audio-only telehealth visits accepted for risk adjustment?" -v
python -m rag ask "Is member MBR-1003 coverage active?"          # tool call
python -m rag ask "What is the capital of France?"               # refusal
python -m rag ask "Are stamped signatures acceptable?" --simulate bad_json -v      # repair (offline only)
python -m rag ask "Is member MBR-1001 coverage active?" --simulate tool_timeout -v # timeout
python -m rag chat
```
Exit code: 0 ok, 1 error response, 2 startup error. Python use: `GroundedQAService().ask("...")` returns a `ServiceResponse`.

## HTTP API
Set `SERVICE_API_KEY` in `.env`, then:
```bash
uvicorn rag.api:create_app --factory --port 8000
```
| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /health` | none | liveness and chunk count |
| `POST /ask` | `X-API-Key` header | body `{"query": "..."}`, returns the response JSON below |

Status codes: 200 (answered, partial or refused: check `status`), 401 bad key, 422 invalid input, 502 model failure. Interactive docs: `http://localhost:8000/docs`.

```bash
curl -X POST http://localhost:8000/ask -H "X-API-Key: YOUR_SERVICE_KEY" \
  -H "Content-Type: application/json" -d '{"query":"Is member MBR-1003 coverage active?"}'
```
This is a local/pilot API with one shared key: no HTTPS, rate limiting or per-user access. Add those before hosting it.

## Test and evaluate
```bash
python -m pytest -q
python eval/run_eval.py --out docs/eval_results.md
```

## Output
JSON defined in `rag/schemas.py`: `status` (answered/partial/refused/error), `answer` with inline `[chunk_id]`, `citations`, `retrieved`, `tool_calls`, `confidence`, `missing_information`, `needs_human_review`, `review_reasons`, `usage`. See `samples/`.

## Structure and module flow
| Module | Purpose | Input → output |
|---|---|---|
| `rag/config.py` | Settings | env → `Settings` |
| `rag/chunking.py` | Section/sentence chunking | files → `Chunk`s |
| `rag/retrieval.py` | In-memory vector store | query → scored chunks |
| `rag/tools.py` | Tool specs, validation, timeout, retry | tool call → `ToolRecord` |
| `rag/llm.py` | LLM clients, HTTP backoff | messages → `LLMReply` |
| `rag/guardrails.py` | PHI redaction, claim verification | claim + sources → pass/reason |
| `rag/service.py` | Orchestration | query → `ServiceResponse` |
| `rag/__main__.py` | CLI | args → JSON |
| `rag/api.py` | HTTP API | request → JSON |
| `prompts/` | System prompt v1, v2 | |
| `data/`, `eval/`, `tests/`, `samples/`, `docs/` | Corpus and mocks, eval, tests, example runs, write-ups | |

## Assumptions
- CLI and API both satisfy the "service or script" requirement. All data is synthetic.
- One `.md`/`.txt` file per document; `#` title, `##` sections. Patient notes carry the member ID in the title.
- Single question, no conversation memory.

## Limitations
See `docs/ARCHITECTURE.md`. Most important: offline results do not measure LLM quality; lexical retrieval misses paraphrases; grounding checks cannot prove a quote truly answers the question.

## Future improvements
Hybrid retrieval plus reranker; entailment check per claim; per-user authentication, HTTPS and rate limiting for the API; structured patient filter on metadata; larger clinician-labelled eval set run in CI.
