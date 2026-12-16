"""Mock external tools with argument validation, timeout and one retry."""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from .schemas import ToolRecord

ICD_PATTERN = r"\b[A-TV-Z]\d{2}(?:\.\d{1,4})?\b"
MEMBER_PATTERN = r"\bMBR-\d{4}\b"

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "lookup_icd10",
        "description": "Look up ICD-10-CM codes by code or by condition description.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "check_eligibility",
        "description": "Check a member's plan eligibility. member_id looks like MBR-1001.",
        "parameters": {"type": "object", "properties": {"member_id": {"type": "string"}},
                       "required": ["member_id"], "additionalProperties": False}}},
]


class ToolRunner:
    def __init__(self, mock_dir, timeout_s: float, delay_s: float = 0.0, retries: int = 1):
        self.icd = json.loads((mock_dir / "icd10.json").read_text(encoding="utf-8"))
        self.members = json.loads((mock_dir / "eligibility.json").read_text(encoding="utf-8"))
        self.timeout_s, self.delay_s, self.retries = timeout_s, delay_s, retries
        self.functions = {"lookup_icd10": (self._lookup_icd10, "query"),
                          "check_eligibility": (self._check_eligibility, "member_id")}

    def _lookup_icd10(self, query: str) -> dict:
        q = query.strip().lower()
        words = set(re.findall(r"[a-z0-9]+", q))
        matches = {c: d for c, d in self.icd.items() if c.lower() == q}
        if not matches and words:
            matches = {c: d for c, d in self.icd.items()
                       if words <= set(re.findall(r"[a-z0-9]+", d.lower()))}
        return {"found": bool(matches),
                "matches": [f"{c}: {d}" for c, d in matches.items()]}

    def _check_eligibility(self, member_id: str) -> dict:
        key = member_id.strip().upper()
        if not re.fullmatch(MEMBER_PATTERN, key):
            raise ValueError("member_id must look like MBR-1001")
        record = self.members.get(key)
        if not record:
            return {"found": False, "member_id": key}
        return {"found": True, "member_id": key, **record,
                "summary": f"{key} coverage is {'active' if record['active'] else 'inactive'} "
                           f"on {record['plan']}, effective through {record['effective_through']}."}

    def _delayed(self, function, value):
        time.sleep(self.delay_s)  # simulates network latency
        return function(value)

    def run(self, source_id: str, name: str, arguments: dict) -> ToolRecord:
        def record(ok: bool, result: dict) -> ToolRecord:
            return ToolRecord(source_id=source_id, name=name, arguments=arguments, ok=ok,
                              result=json.dumps(result))

        if name not in self.functions:
            return record(False, {"error": f"unknown tool {name}"})
        function, parameter = self.functions[name]
        if set(arguments) != {parameter} or not isinstance(arguments[parameter], str):
            return record(False, {"error": f"expected one string argument '{parameter}'"})
        error = ""
        for _ in range(self.retries + 1):
            pool = ThreadPoolExecutor(max_workers=1)
            try:
                future = pool.submit(self._delayed, function, arguments[parameter])
                result = future.result(timeout=self.timeout_s)
                return record(result.get("found", True), result)
            except FutureTimeout:
                error = f"tool timed out after {self.timeout_s}s"
            except ValueError as exc:
                return record(False, {"error": str(exc)})
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        return record(False, {"error": error})
