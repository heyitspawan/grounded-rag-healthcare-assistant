"""CLI: python -m rag ask "question" | python -m rag chunks | python -m rag chat"""
import argparse
import logging
import sys

from .config import Settings, load_env_file
from .llm import LLMError
from .service import GroundedQAService


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m rag", description="Grounded QA service")
    parser.add_argument("command", choices=["ask", "chat", "chunks"])
    parser.add_argument("query", nargs="?", default="")
    parser.add_argument("--simulate", choices=["bad_json", "tool_timeout"], default="",
                        help="inject a failure (bad_json applies to the offline provider only)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show logs on stderr")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR,
                        format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    load_env_file()
    try:
        service = GroundedQAService(Settings(), fault=args.simulate)
    except (LLMError, ValueError, OSError) as exc:
        print(f"Startup error: {exc}", file=sys.stderr)
        return 2
    if args.command == "chunks":
        for c in service.store.chunks:
            print(f"{c.chunk_id:24} [{c.section}] {c.text}")
        return 0
    if args.command == "ask":
        response = service.ask(args.query)
        print(response.model_dump_json(indent=2))
        return 1 if response.status == "error" else 0
    while True:
        try:
            query = input("query> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if query in {"", "exit", "quit"}:
            return 0
        print(service.ask(query).model_dump_json(indent=2))


if __name__ == "__main__":
    sys.exit(main())
