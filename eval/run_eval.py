"""Scored evaluation. Usage: python eval/run_eval.py [--out report.md] [--delay seconds]. Exit 1 on any failure."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.config import Settings, load_env_file  # noqa: E402
from rag.service import GroundedQAService  # noqa: E402


def score(case: dict, r) -> list[str]:
    failures = []
    if r.status != case["expect_status"]:
        failures.append(f"status={r.status}")
    cited = [c.source_id for c in r.citations]
    failures += [f"missing citation {p}" for p in case["expect_citations"]
                 if not any(i.startswith(p) for i in cited)]
    used = {t.name for t in r.tool_calls if t.ok}
    failures += [f"tool not called {t}" for t in case["expect_tools"] if t not in used]
    failures += [f"answer lacks '{x}'" for x in case["answer_includes"]
                 if x.lower() not in r.answer.lower()]
    failures += [f"answer leaks '{x}'" for x in case["answer_excludes"] if x in r.answer]
    return failures


def main() -> int:
    load_env_file()
    service = GroundedQAService(Settings())
    cases = json.loads((Path(__file__).parent / "eval_set.json").read_text(encoding="utf-8"))
    rows, passed, cost, latencies, model = [], 0, 0.0, [], ""
    # --delay SECONDS spaces out cases to stay within free-tier rate limits.
    delay = float(sys.argv[sys.argv.index("--delay") + 1]) if "--delay" in sys.argv else 0.0
    for case in cases:
        time.sleep(delay)
        r = service.ask(case["query"])
        failures = score(case, r)
        passed += not failures
        cost += r.usage.estimated_cost_usd
        latencies.append(r.usage.latency_ms)
        model = r.usage.model
        rows.append(f"| {case['id']} | {case['expect_status']} | {r.status} | "
                    f"{r.confidence.score:.2f} | {'PASS' if not failures else 'FAIL: ' + ', '.join(failures)} |")
    report = "\n".join([
        f"# Eval results ({model})", "",
        "| case | expected | got | confidence | result |", "|---|---|---|---|---|", *rows, "",
        f"**Passed {passed}/{len(cases)} ({passed / len(cases):.0%})** | "
        f"max latency {max(latencies)} ms | estimated cost ${cost:.5f}"])
    print(report)
    if "--out" in sys.argv:
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text(report + "\n", encoding="utf-8")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
