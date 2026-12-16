# Walkthrough video script (~7 min)
Before recording: set `LLM_PROVIDER=openai` and a key in `.env`, run every command once, and re-run the eval. Never show the key.

| Min | Show | Say |
|---|---|---|
| 0:00 | README | Goal: answers only from the corpus, cited, validated, refuses when unsure |
| 0:45 | `data/corpus`, `python -m rag chunks` | Section + sentence chunking; why 90 words / 1 overlap |
| 1:45 | telehealth question with `-v` | Retrieval scores, citation, quote, confidence, usage |
| 2:45 | MBR-1003 eligibility; ICD code for chronic systolic heart failure | Model requests tool, service validates and runs it |
| 3:30 | capital of France; HbA1c of MBR-1002 | Refusal before the model call; no cross-patient leak |
| 4:15 | `service.py`, `guardrails.py` | Claim checks; schema and repair loop |
| 5:00 | `tool_timeout`; `LLM_PROVIDER=offline` with `bad_json` | Failure handling |
| 5:45 | pytest, `run_eval.py` | Results and what they do not prove |
| 6:30 | `docs/ARCHITECTURE.md` | Human review, PHI, cost, limits, next steps |

## Likely interview questions
- **Why TF-IDF?** Transparent, deterministic, enough for 8 documents; embeddings are a config switch. Weakness: paraphrases.
- **How is grounding enforced?** In code: verbatim quote, numbers, negation, overlap. Not a proof of relevance.
- **Why no LangChain?** The loop is small; I can show and test every step.
- **Is confidence reliable?** No, it is a heuristic for triage; calibration needs labelled data.
- **Prompt injection?** Documents marked as data, tools are read-only and argument-checked, output verified. Reduced, not eliminated.
