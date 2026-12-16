"""Enforced data contracts: what the model must return and what the service returns."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Claim(Strict):
    text: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    quote: str = Field(min_length=3)


class ModelAnswer(Strict):
    """Raw LLM output. Treated as untrusted until grounding checks pass."""
    status: Literal["answered", "partial", "insufficient_context"]
    claims: list[Claim]
    missing_information: list[str]

    @model_validator(mode="after")
    def consistent(self):
        if self.status == "insufficient_context" and self.claims:
            raise ValueError("insufficient_context must have no claims")
        if self.status != "insufficient_context" and not self.claims:
            raise ValueError(f"status '{self.status}' requires at least one claim")
        return self


class Citation(Strict):
    source_id: str
    document: str
    section: str
    quote: str


class ToolRecord(Strict):
    source_id: str
    name: str
    arguments: dict
    ok: bool
    result: str


class Confidence(Strict):
    score: float = Field(ge=0, le=1)
    level: Literal["high", "medium", "low"]


class Usage(Strict):
    model: str
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0
    tokens_estimated: bool = False


class ServiceResponse(Strict):
    query: str
    status: Literal["answered", "partial", "refused", "error"]
    answer: str
    citations: list[Citation]
    retrieved: list[dict]
    tool_calls: list[ToolRecord]
    confidence: Confidence
    missing_information: list[str]
    needs_human_review: bool
    review_reasons: list[str]
    usage: Usage
