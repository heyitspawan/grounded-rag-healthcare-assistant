import io
import json
import urllib.error

import pytest

from rag.chunking import pack
from rag.config import Settings
from rag.guardrails import check_claim, redact
from rag.llm import LLMError, LLMReply, post_json
from rag.schemas import Claim
from rag.service import GroundedQAService

Q = "Are stamped signatures acceptable on encounter notes?"


@pytest.fixture
def settings():
    return Settings(llm_provider="offline", tool_timeout_s=0.05)


class Scripted:
    """Fake model that returns prepared replies, to test how the service treats bad output."""
    model = "scripted"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def complete(self, messages, tools):
        self.calls += 1
        reply = self.replies[min(self.calls, len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return LLMReply(reply if isinstance(reply, str) else json.dumps(reply))


def answer(text, quote, source="policy_signature#1"):
    return {"status": "answered", "missing_information": [],
            "claims": [{"text": text, "source_id": source, "quote": quote}]}


GOOD = answer("Stamped signatures are not acceptable.", "Stamped signatures are not acceptable.")


def test_chunks_respect_size_and_overlap():
    chunks = pack([f"Sentence number {i} here." for i in range(20)], 12, 1)
    assert all(len(c.split()) <= 12 for c in chunks)
    assert chunks[1].startswith(chunks[0].split(". ")[-1])


def test_oversized_sentence_is_split():
    assert len(pack(["word " * 250], 90, 1)) == 3


@pytest.mark.parametrize("text,quote,source", [
    ("Stamped signatures are acceptable.", "Stamped signatures are not acceptable.", "s"),
    ("Fix within 90 days.", "Fix within 30 days.", "s"),
    ("Fix within 30 days.", "an invented quote", "s"),
    ("Fix within 30 days.", "Fix within 30 days.", "other"),
])
def test_unsupported_claims_are_rejected(text, quote, source):
    sources = {"s": "Stamped signatures are not acceptable. Fix within 30 days."}
    assert check_claim(Claim(text=text, source_id=source, quote=quote), sources)


def test_phi_is_redacted():
    out = redact("SSN 123-45-6789, mail a@b.com, call 555-123-4567, MRN: 1234567")
    assert not any(x in out for x in ("123-45-6789", "a@b.com", "555-123", "1234567"))


def test_malformed_json_is_repaired(settings):
    client = Scripted("not json {", GOOD)
    r = GroundedQAService(settings, client).ask(Q)
    assert r.status == "answered" and client.calls == 2


def test_extra_field_is_repaired(settings):
    client = Scripted({**GOOD, "confidence": 1}, GOOD)
    assert GroundedQAService(settings, client).ask(Q).status == "answered"


def test_repairs_are_bounded(settings):
    client = Scripted("garbage")
    r = GroundedQAService(settings, client).ask(Q)
    assert r.status == "error" and client.calls == settings.max_repairs + 1
    assert r.needs_human_review


def test_hallucinated_answer_is_refused(settings):
    fake = answer("Stamped signatures are fine.", "Stamped signatures are fine.")
    r = GroundedQAService(settings, Scripted(fake)).ask(Q)
    assert r.status == "refused" and not r.citations


def test_empty_retrieval_skips_the_model(settings):
    client = Scripted(GOOD)
    r = GroundedQAService(settings, client).ask("zebra quantum volcano")
    assert r.status == "refused" and client.calls == 0


@pytest.mark.parametrize("query", ["", "   ", "x" * 1001])
def test_invalid_query(settings, query):
    assert GroundedQAService(settings).ask(query).status == "error"


def test_llm_failure_returns_structured_error(settings):
    r = GroundedQAService(settings, Scripted(LLMError("rate limited"))).ask(Q)
    assert r.status == "error" and "rate limited" in r.answer


def test_tool_timeout_is_flagged(settings):
    r = GroundedQAService(settings, fault="tool_timeout").ask("Is member MBR-1001 coverage active?")
    assert r.tool_calls[0].ok is False and r.needs_human_review
    assert any("timed out" in reason for reason in r.review_reasons)


@pytest.mark.parametrize("name,args", [("delete_all", {}), ("check_eligibility", {"member_id": "1"}),
                                       ("lookup_icd10", {"wrong": "x"})])
def test_bad_tool_calls_are_contained(settings, name, args):
    assert GroundedQAService(settings).tools.run("tool:1", name, args).ok is False


def test_rate_limit_is_retried(monkeypatch):
    attempts, waits = [], []

    def fake_open(request, timeout):
        attempts.append(1)
        if len(attempts) < 3:
            raise urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None)
        return io.BytesIO(b'{"ok": true}')

    monkeypatch.setattr("urllib.request.urlopen", fake_open)
    assert post_json("http://x", {}, "k", 1, sleep=waits.append) == {"ok": True}
    assert waits == [1, 2]


def test_auth_error_is_not_retried(monkeypatch):
    def fake_open(request, timeout):
        raise urllib.error.HTTPError("u", 401, "Unauthorized", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", fake_open)
    with pytest.raises(LLMError, match="401"):
        post_json("http://x", {}, "k", 1, sleep=lambda _: pytest.fail("retried"))


def test_truncated_output_asks_for_shorter_reply(settings):
    class Truncating(Scripted):
        def complete(self, messages, tools):
            reply = super().complete(messages, tools)
            if self.calls == 1:
                reply.truncated = True
            else:
                assert "cut off" in messages[-1]["content"]
            return reply

    assert GroundedQAService(settings, Truncating(GOOD)).ask(Q).status == "answered"
