"""LLM clients. Both expose complete(messages, tools) -> LLMReply."""
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .chunking import split_sentences
from .tools import ICD_PATTERN, MEMBER_PATTERN


class LLMError(Exception):
    """The model could not be reached or returned an unusable HTTP response."""


@dataclass
class LLMReply:
    content: str = ""
    tool_calls: list = field(default_factory=list)  # OpenAI tool_call dicts
    input_tokens: int = 0
    output_tokens: int = 0
    estimated: bool = False
    truncated: bool = False  # provider stopped at the output token limit


def post_json(url: str, payload: dict, api_key: str, timeout: float, attempts: int = 4,
              sleep=time.sleep) -> dict:
    """POST with exponential backoff on rate limits, server errors and timeouts."""
    request = urllib.request.Request(
        url, json.dumps(payload).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    for attempt in range(attempts):
        wait = 2 ** attempt
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and exc.code < 500:
                detail = exc.read(300).decode(errors="replace") if exc.fp else ""
                raise LLMError(f"HTTP {exc.code}: {exc.reason} {detail}".strip()) from exc
            retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
            wait = min(float(retry_after), 30) if retry_after.isdigit() else wait
            reason = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as exc:
            reason = str(exc)
        if attempt < attempts - 1:
            sleep(wait)
    raise LLMError(f"request failed after {attempts} attempts: {reason}")


class OpenAIClient:
    def __init__(self, settings):
        if not settings.api_key:
            raise LLMError("LLM_API_KEY is required when LLM_PROVIDER=openai")
        self.s, self.model = settings, settings.model

    def complete(self, messages: list, tools: list | None) -> LLMReply:
        payload = {"model": self.model, "messages": messages, "temperature": 0,
                   "max_tokens": self.s.max_tokens}
        if self.s.reasoning_effort:  # for "thinking" models such as Gemini
            payload["reasoning_effort"] = self.s.reasoning_effort
        if tools:
            payload["tools"] = tools
        else:
            payload["response_format"] = {"type": "json_object"}
        data = post_json(f"{self.s.base_url.rstrip('/')}/chat/completions", payload, self.s.api_key,
                         self.s.llm_timeout_s)
        try:
            choice, usage = data["choices"][0], data.get("usage", {})
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("unexpected response shape from provider") from exc
        return LLMReply(message.get("content") or "", message.get("tool_calls") or [],
                        usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                        truncated=choice.get("finish_reason") == "length")

    def embed(self, texts: list[str]) -> list[list[float]]:
        data = post_json(f"{self.s.base_url.rstrip('/')}/embeddings",
                         {"model": self.s.embedding_model, "input": texts},
                         self.s.api_key, self.s.llm_timeout_s)
        try:
            return [row["embedding"] for row in data["data"]]
        except (KeyError, TypeError) as exc:
            raise LLMError("unexpected embeddings response from provider") from exc


class OfflineClient:
    """Deterministic extractive stand-in. NOT a language model.

    It lets the whole pipeline (tool loop, validation, repair, grounding) run and be tested
    without a key. `fault="bad_json"` corrupts the first answer to demonstrate repair.
    """
    model = "offline-extractive"

    def __init__(self, store, fault: str = ""):
        self.store, self.fault, self._faulted = store, fault, False

    def complete(self, messages: list, tools: list | None) -> LLMReply:
        user = messages[1]["content"]
        query = user.rsplit("<question>", 1)[1].split("</question>")[0]
        results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        if tools and not results:
            calls = self._plan_tools(query)
            if calls:
                return self._reply(messages, "", calls)
        content = json.dumps(self._answer(query, user, results))
        if self.fault == "bad_json" and not self._faulted:
            self._faulted, content = True, "Sure! Here is the answer: " + content[:40]
        return self._reply(messages, content, [])

    def _reply(self, messages, content, calls) -> LLMReply:
        size = len(json.dumps(messages)) + len(content) + len(json.dumps(calls))
        return LLMReply(content, calls, (size - len(content)) // 4, len(content) // 4, True)

    def _plan_tools(self, query: str) -> list:
        wanted = [("check_eligibility", {"member_id": m}) for m in
                  re.findall(MEMBER_PATTERN, query, re.I)
                  if re.search(r"eligib|coverage|covered|active|enrol", query, re.I)]
        if re.search(r"icd|\bcode for\b", query, re.I):
            codes = re.findall(ICD_PATTERN, query)
            phrase = re.search(r"\b(?:code for|code of)\s+([^?.,]+)", query, re.I)
            for term in codes or ([phrase.group(1).strip()] if phrase else []):
                wanted.append(("lookup_icd10", {"query": term}))
        return [{"id": f"call_{i}", "type": "function",
                 "function": {"name": n, "arguments": json.dumps(a)}}
                for i, (n, a) in enumerate(wanted, 1)]

    def _answer(self, query: str, user: str, results: list) -> dict:
        claims = []
        for result in results:
            data = result["data"]
            lines = [data["summary"]] if data.get("summary") else data.get("matches", [])
            claims += [{"text": t, "source_id": result["source_id"], "quote": t} for t in lines]
        if not claims:
            scored = []
            blocks = re.findall(r'<chunk id="([^"]+)" title="([^"]*)" section="([^"]*)">\n(.*?)\n</chunk>',
                                user, re.S)
            members = {m.upper() for m in re.findall(MEMBER_PATTERN, query, re.I)}
            for chunk_id, title, section, text in blocks:
                if members and not any(m in title for m in members):
                    continue
                for sentence in split_sentences(text):
                    context = f"{title} {section} {sentence}"
                    scored.append((self.store.coverage(query, context),
                                   self.store.coverage(query, sentence), chunk_id, sentence))
            scored.sort(reverse=True)
            if scored and scored[0][0] >= 0.5:
                best = scored[0][0]
                claims = [{"text": s, "source_id": c, "quote": s}
                          for score, own, c, s in scored[:3] if score >= 0.85 * best and own > 0]
        if not claims:
            return {"status": "insufficient_context", "claims": [],
                    "missing_information": ["The retrieved sources do not answer this question."]}
        return {"status": "answered", "claims": claims, "missing_information": []}
