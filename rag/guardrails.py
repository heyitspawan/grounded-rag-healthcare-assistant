"""Deterministic checks that do not rely on the model behaving well."""
import re

from .retrieval import tokenize

PHI_PATTERNS = {
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
    "EMAIL": r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
    "PHONE": r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b",
    "MRN": r"\bMRN[:# ]*\d{5,}\b",
    "DOB": r"\b(?:DOB|date of birth)[: ]*\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b",
}
NEGATIONS = r"\b(no|not|never|without|denies|denied|inactive)\b"


def redact(text: str) -> str:
    """Pattern-based redaction. A safety net only: it does not catch names or addresses."""
    for label, pattern in PHI_PATTERNS.items():
        text = re.sub(pattern, f"[{label}]", text, flags=re.I)
    return text


def _normalise(text: str) -> str:
    return " ".join(text.split()).lower()


def check_claim(claim, sources: dict[str, str]) -> str | None:
    """Return None if the claim is supported, otherwise the reason it was rejected."""
    source = sources.get(claim.source_id)
    if source is None:
        return f"unknown source '{claim.source_id}'"
    if _normalise(claim.quote) not in _normalise(source):
        return "quote not found verbatim in the cited source"
    # Numbers and codes in the claim must be present in the quote itself.
    numbers = lambda t: set(re.findall(r"[a-z]*\d+(?:\.\d+)?", t.lower()))
    if numbers(claim.text) - numbers(claim.quote):
        return "claim contains a number or code that is not in the quote"
    negated = lambda t: bool(re.search(NEGATIONS, t, re.I))
    if negated(claim.text) != negated(claim.quote):
        return "claim and quote disagree on negation"
    terms = set(tokenize(claim.text))
    if terms and len(terms & set(tokenize(claim.quote))) / len(terms) < 0.6:
        return "claim wording is not sufficiently supported by the quote"
    return None
