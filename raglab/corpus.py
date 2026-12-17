from dataclasses import dataclass
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "data" / "documents"

@dataclass(frozen=True)
class Sentence:
    id: str
    doc_id: str
    title: str
    text: str
    source: str = ""
    page: int = 1
    format: str = "md"

@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    sentences: tuple[Sentence, ...]

    @property
    def text(self):
        return " ".join(s.text for s in self.sentences)

def load_corpus(folder=DEFAULT_CORPUS):
    docs = {}
    folder = Path(folder)
    for path in sorted(folder.glob("*.md")):
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        if not lines:
            continue
        title = lines[0].lstrip("# ").strip()
        body = " ".join(line.strip() for line in lines[1:] if line.strip())
        # Splits at sentence endings followed by uppercase words, preserving decimals and p.m.
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", body)
        sentences = tuple(
            Sentence(
                f"{path.stem}:s{i}",
                path.stem,
                title,
                s.strip(),
                source=str(path),
                page=1,
                format="md",
            )
            for i, s in enumerate(parts, 1)
            if s.strip()
        )
        if sentences:
            docs[path.stem] = sentences
    if not docs:
        raise ValueError(f"No nonempty Markdown documents found in {folder}")
    return docs

def make_chunks(docs, size=2, overlap=0):
    if size < 1:
        raise ValueError("chunk size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("chunk overlap must be non-negative and smaller than chunk size")
    chunks = []
    for doc_id, sentences in docs.items():
        chunk_number = 1
        step = size - overlap
        for start in range(0, len(sentences), step):
            items = sentences[start:start+size]
            chunks.append(Chunk(f"{doc_id}:c{chunk_number}", doc_id, items[0].title, items))
            chunk_number += 1
            if start + size >= len(sentences):
                break
    return chunks
