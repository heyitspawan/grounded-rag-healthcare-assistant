"""Pipeline: validate -> retrieve -> reason with tools -> validate/repair -> verify -> respond."""
import json
import logging
import re
import time

from pydantic import ValidationError

from .chunking import load_corpus
from .config import Settings
from .guardrails import check_claim, redact
from .llm import LLMError, OfflineClient, OpenAIClient
from .retrieval import VectorStore
from .schemas import Citation, Confidence, ModelAnswer, ServiceResponse, Usage
from .tools import MEMBER_PATTERN, TOOL_SPECS, ToolRunner

log = logging.getLogger("rag")
MAX_QUERY_CHARS = 1000
MAX_TOOL_ROUNDS = 3


def parse_answer(raw: str) -> ModelAnswer:
    """Parse model text. Only code fences are tolerated; anything else triggers a repair."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    return ModelAnswer.model_validate_json(text)


class GroundedQAService:
    def __init__(self, settings: Settings | None = None, client=None, fault: str = ""):
        self.s = settings or Settings()
        chunks = load_corpus(self.s.corpus_dir, self.s.chunk_max_words, self.s.overlap_sentences)
        live = self.s.llm_provider == "openai"
        if self.s.llm_provider not in ("openai", "offline"):
            raise ValueError("LLM_PROVIDER must be 'offline' or 'openai'")
        remote = OpenAIClient(self.s) if live and client is None else None
        embedder = remote.embed if remote and self.s.embedding_model else None
        self.store = VectorStore(chunks, embedder)
        self.fault = fault
        self._client = client or remote
        delay = self.s.tool_timeout_s * 2 if fault == "tool_timeout" else 0.0
        self.tools = ToolRunner(self.s.mock_dir, self.s.tool_timeout_s, delay)
        prompt = self.s.prompt_path.read_text(encoding="utf-8")
        self.system_prompt = prompt.replace("{schema}", json.dumps(ModelAnswer.model_json_schema()))

    def ask(self, query: str) -> ServiceResponse:
        started = time.perf_counter()
        client = self._client or OfflineClient(self.store, self.fault)
        usage = Usage(model=client.model)
        query = redact((query or "").strip())
        state = {"query": query, "usage": usage, "tools": [], "hits": [], "started": started}

        if not query or len(query) > MAX_QUERY_CHARS:
            return self._respond(state, "error",
                                 f"Query must be 1-{MAX_QUERY_CHARS} characters.", ["invalid input"])
        try:
            hits = self.store.search(query, self.s.top_k, self.s.min_score)
            hits = self._scope_to_member(query, hits)
            state["hits"] = hits = self._fit_budget(hits)
            if not hits:  # Refuse before spending a single token.
                return self._respond(state, "refused", "No relevant content in the corpus.",
                                     ["empty retrieval"])
            answer, problem = self._reason(client, state)
        except LLMError as exc:
            log.error("llm_failure error=%s", exc)
            return self._respond(state, "error", f"Language model unavailable: {exc}",
                                 ["llm failure"])
        if answer is None:
            return self._respond(state, "error", problem, ["invalid model output"])
        return self._verify(state, answer)

    def _scope_to_member(self, query, hits):
        """If a query names a member, never feed another member's chart to the model."""
        wanted = {m.upper() for m in re.findall(MEMBER_PATTERN, query, re.I)}
        if not wanted:
            return hits
        return [(c, s) for c, s in hits
                if not (found := set(re.findall(MEMBER_PATTERN, c.title))) or found & wanted]

    def _fit_budget(self, hits):
        kept, words = [], 0
        for chunk, score in hits:
            words += len(chunk.searchable.split())
            if kept and words > self.s.max_context_words:
                break
            kept.append((chunk, score))
        return kept

    def _call(self, client, messages, tools, usage):
        reply = client.complete(messages, tools)
        usage.llm_calls += 1
        usage.input_tokens += reply.input_tokens
        usage.output_tokens += reply.output_tokens
        usage.tokens_estimated |= reply.estimated
        return reply

    def _reason(self, client, state):
        context = "\n".join(
            f'<chunk id="{c.chunk_id}" title="{c.title}" section="{c.section}">\n'
            f"{redact(c.text)}\n</chunk>" for c, _ in state["hits"])
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": f"{context}\n<question>{state['query']}</question>"}]
        repairs, rounds, error = 0, 0, ""
        while repairs <= self.s.max_repairs:
            tools = TOOL_SPECS if rounds < MAX_TOOL_ROUNDS else None
            reply = self._call(client, messages, tools, state["usage"])
            if reply.truncated:  # Re-asking unchanged would just truncate again.
                repairs += 1
                error = "output truncated at the token limit"
                log.warning("truncated_output attempt=%d", repairs)
                messages.append({"role": "user", "content":
                                 "Your reply was cut off. Return the JSON with at most 3 short claims."})
                continue
            if reply.tool_calls and tools:
                rounds += 1
                messages.append({"role": "assistant", "content": reply.content or None,
                                 "tool_calls": reply.tool_calls})
                for call in reply.tool_calls:
                    messages.append(self._run_tool(call, state))
                continue
            try:
                return parse_answer(reply.content), ""
            except ValidationError as exc:
                repairs += 1
                error = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'root'}: {e['msg']}"
                                  for e in exc.errors()[:3])
                log.warning("invalid_output attempt=%d error=%s", repairs, error)
                messages += [{"role": "assistant", "content": reply.content},
                             {"role": "user", "content":
                              f"Your reply was invalid ({error}). Return only the corrected JSON object."}]
        return None, f"Model output failed validation after {repairs} attempts: {error}"

    def _run_tool(self, call, state) -> dict:
        source_id = f"tool:{len(state['tools']) + 1}"
        try:
            name = call["function"]["name"]
            arguments = json.loads(call["function"]["arguments"])
            if not isinstance(arguments, dict):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            name, arguments = "invalid", {}
        record = self.tools.run(source_id, name, arguments)
        state["tools"].append(record)
        log.info("tool_call name=%s ok=%s", record.name, record.ok)
        content = json.dumps({"source_id": source_id, "ok": record.ok,
                              "data": json.loads(record.result)})
        return {"role": "tool", "tool_call_id": call.get("id", source_id), "content": content}

    def _verify(self, state, answer: ModelAnswer) -> ServiceResponse:
        chunks = {c.chunk_id: c for c, _ in state["hits"]}
        sources = {i: redact(c.text) for i, c in chunks.items()}
        for t in state["tools"]:
            if t.ok:
                data = json.loads(t.result)
                sources[t.source_id] = " ".join(
                    ([data["summary"]] if "summary" in data else []) + data.get("matches", []))
        good, reasons = [], []
        for claim in answer.claims:
            rejection = check_claim(claim, sources)
            if rejection:
                reasons.append(f"claim removed: {rejection}")
            else:
                good.append(claim)
        reasons += [f"tool {t.name} failed: {json.loads(t.result).get('error', 'no record found')}"
                    for t in state["tools"] if not t.ok]
        missing = list(answer.missing_information)
        if not good:
            return self._respond(state, "refused", "The sources do not support an answer.",
                                 reasons or ["insufficient context"], missing)
        status = "partial" if reasons or answer.status == "partial" else "answered"
        text = " ".join(f"{c.text} [{c.source_id}]" for c in good)
        citations = []
        for c in good:
            chunk = chunks.get(c.source_id)
            citations.append(Citation(
                source_id=c.source_id, quote=c.quote,
                document=chunk.document if chunk else "external tool",
                section=chunk.section if chunk else "result"))
        supported = len(good) / len(answer.claims)
        return self._respond(state, status, text, reasons, missing, citations, supported)

    def _respond(self, state, status, answer, reasons, missing=None, citations=None,
                 supported=0.0) -> ServiceResponse:
        usage, hits = state["usage"], state["hits"]
        score = 0.0
        if citations:
            # Heuristic, not a probability: claim support + query-evidence overlap.
            cited = {c.source_id for c in citations}
            evidence = " ".join([c.searchable for c, _ in hits if c.chunk_id in cited]
                                + [c.quote for c in citations])
            score = 0.6 * supported + 0.4 * self.store.coverage(state["query"], evidence)
            if any(s.startswith("tool:") for s in cited):
                score = max(score, 0.6 * supported + 0.25)
            if status == "partial":
                score = min(score, 0.59)
        level = "high" if score >= 0.8 else "medium" if score >= 0.6 else "low"
        usage.estimated_cost_usd = round(
            (usage.input_tokens * self.s.price_in + usage.output_tokens * self.s.price_out) / 1e6, 6)
        usage.latency_ms = round((time.perf_counter() - state["started"]) * 1000)
        if status != "answered" and not missing:
            missing = ["A human should check the source documents for this question."]
        if level != "high" and status == "answered":
            reasons = reasons + ["confidence below high"]
        log.info("request status=%s confidence=%.2f llm_calls=%d latency_ms=%d",
                 status, score, usage.llm_calls, usage.latency_ms)
        return ServiceResponse(
            query=state["query"][:MAX_QUERY_CHARS], status=status, answer=answer,
            citations=citations or [], tool_calls=state["tools"],
            retrieved=[{"chunk_id": c.chunk_id, "score": round(s, 3)} for c, s in hits],
            confidence=Confidence(score=round(min(score, 1.0), 2), level=level),
            missing_information=missing or [],
            needs_human_review=status != "answered" or level != "high",
            review_reasons=reasons, usage=usage)
