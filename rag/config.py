"""All tunable settings, read from environment variables (optionally a .env file)."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env_file(path: Path = ROOT / ".env") -> None:
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def _env(name: str, default, cast=str):
    return field(default_factory=lambda: cast(os.getenv(name) or default))


@dataclass
class Settings:
    llm_provider: str = _env("LLM_PROVIDER", "offline")
    api_key: str = _env("LLM_API_KEY", "")
    base_url: str = _env("LLM_BASE_URL", "https://api.openai.com/v1")
    model: str = _env("LLM_MODEL", "gpt-4.1-mini")
    max_tokens: int = _env("LLM_MAX_TOKENS", 800, int)
    reasoning_effort: str = _env("LLM_REASONING_EFFORT", "")
    embedding_model: str = _env("EMBEDDING_MODEL", "")
    price_in: float = _env("PRICE_INPUT_PER_M", 0.40, float)
    price_out: float = _env("PRICE_OUTPUT_PER_M", 1.60, float)
    top_k: int = _env("TOP_K", 4, int)
    min_score: float = _env("MIN_SCORE", 0.08, float)
    chunk_max_words: int = _env("CHUNK_MAX_WORDS", 90, int)
    overlap_sentences: int = _env("CHUNK_OVERLAP_SENTENCES", 1, int)
    max_context_words: int = _env("MAX_CONTEXT_WORDS", 1500, int)
    tool_timeout_s: float = _env("TOOL_TIMEOUT_S", 2.0, float)
    llm_timeout_s: float = _env("LLM_TIMEOUT_S", 30, float)
    max_repairs: int = _env("MAX_REPAIRS", 2, int)
    corpus_dir: Path = _env("CORPUS_DIR", ROOT / "data" / "corpus", Path)
    mock_dir: Path = ROOT / "data" / "mock"
    prompt_path: Path = ROOT / "prompts" / "system_v2.txt"
