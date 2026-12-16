"""Section-aware, sentence-based chunking.

Sections (## headings) are never merged, so a chunk never mixes e.g. Assessment and Plan.
Long sections are split on sentence boundaries with a small sentence overlap.
"""
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document: str
    title: str
    section: str
    text: str

    @property
    def searchable(self) -> str:
        """Title and section travel with the text, so patient identity is never lost."""
        return f"{self.title}. {self.section}. {self.text}"


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if s.strip()]


def pack(sentences: list[str], max_words: int, overlap: int) -> list[str]:
    # A single over-long "sentence" (tables, OCR text) is hard-split by words.
    units = []
    for s in sentences:
        words = s.split()
        units += [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
    chunks, current, fresh = [], [], 0
    for unit in units:
        if fresh and len(" ".join(current + [unit]).split()) > max_words:
            chunks.append(" ".join(current))
            current, fresh = (current[-overlap:] if overlap else []), 0
            if len(" ".join(current + [unit]).split()) > max_words:
                current = []
        current.append(unit)
        fresh += 1
    if fresh:
        chunks.append(" ".join(current))
    return chunks


def chunk_document(path: Path, max_words: int, overlap: int) -> list[Chunk]:
    title, section, buffer, sections = path.stem, "General", [], []
    for line in path.read_text(encoding="utf-8").splitlines() + ["## end"]:
        if line.startswith("## "):
            if " ".join(buffer).strip():
                sections.append((section, " ".join(buffer)))
            section, buffer = line[3:].strip(), []
        elif line.startswith("# "):
            title = line[2:].strip()
        else:
            buffer.append(line)
    chunks = []
    for name, body in sections:
        for text in pack(split_sentences(body), max_words, overlap):
            chunks.append(Chunk(f"{path.stem}#{len(chunks) + 1}", path.name, title, name, text))
    return chunks


def load_corpus(directory: Path, max_words: int, overlap: int) -> list[Chunk]:
    files = sorted(p for p in directory.glob("*") if p.suffix in {".md", ".txt"})
    chunks = [c for f in files for c in chunk_document(f, max_words, overlap)]
    if not chunks:
        raise ValueError(f"No documents found in {directory}")
    return chunks
