# Requirement checklist
| Requirement | Status | Where |
|---|---|---|
| 5–10 mock documents | Done (8) | `data/corpus` |
| Query + relevant chunk retrieval, in memory | Done | `retrieval.py` |
| Answer from context with inline citations | Done | `service.py` |
| Corpus restriction demonstrated | Done | refusal samples, tests |
| Chunking reasoning and large-document plan | Done | `ARCHITECTURE.md` |
| Real tool call in loop | Done | `tools.py`, `service.py` |
| Schema JSON, validation, repair | Done | `schemas.py` |
| Prompt v1 → v2 | Done (v1 not measured on a live model) | `PROMPTS.md` |
| Two or more handled failures | Done | tests |
| 5–10 query eval with score | Done (10, offline) | `eval/` |
| Refusal and confidence/missing signal | Done | schema |
| Human-in-loop and PHI notes | Done | `ARCHITECTURE.md` |
| Cost, latency, scale | Done (estimates) | `ARCHITECTURE.md` |
| Architecture note 1–2 pages | Done | `ARCHITECTURE.md` |
| Task 2, six answers | Done, **review in your own words** | `TASK2_ANSWERS.md` |
| **Live end-to-end run with a real model** | **Pending: needs your API key** | `DEMO_SCRIPT.md` |
| **Walkthrough video, 5–10 min** | **Pending: you record** | `DEMO_SCRIPT.md` |
| **Submit repo and video link** | **Pending: you** | |
