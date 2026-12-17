"""Document parsing, deduplication, metadata, and runtime removal."""
import hashlib
import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .corpus import Sentence

LOGGER = logging.getLogger(__name__)


class DocumentStoreError(Exception):
    pass


class DuplicateDocumentError(DocumentStoreError):
    pass


class UnsupportedDocumentError(DocumentStoreError):
    pass


class DocumentParseError(DocumentStoreError):
    pass


@dataclass(frozen=True)
class Page:
    number: int
    text: str


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    format: str
    source: str
    pages: tuple[Page, ...]
    content_hash: str
    removable: bool


def sanitize_id(name: str) -> str:
    value = re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-_")
    return value or "document"


def _title_from_markdown(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title
    return fallback


def _title_from_text(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:120]
    return fallback


def parse_document_bytes(filename: str, data: bytes, source: str,
                         removable: bool = True) -> Document:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".md", ".txt", ".pdf"}:
        raise UnsupportedDocumentError(
            "Unsupported file format. Upload PDF, TXT, or Markdown."
        )
    fallback = sanitize_id(Path(filename).stem)
    content_hash = hashlib.sha256(data).hexdigest()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise DocumentStoreError(
                "PDF support requires the optional pypdf package."
            ) from exc
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = tuple(
                Page(number=index, text=page.extract_text() or "")
                for index, page in enumerate(reader.pages, 1)
            )
        except (OSError, ValueError, RuntimeError) as exc:
            raise DocumentParseError("Could not parse PDF document.") from exc
        title = fallback
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentParseError("Text documents must be UTF-8 encoded.") from exc
        pages = (Page(number=1, text=text),)
        title = (
            _title_from_markdown(text, fallback)
            if suffix == ".md"
            else _title_from_text(text, fallback)
        )
    if not any(page.text.strip() for page in pages):
        raise DocumentParseError("Document contains no extractable text.")
    return Document(
        id=fallback,
        title=title,
        format=suffix.lstrip("."),
        source=source,
        pages=pages,
        content_hash=content_hash,
        removable=removable,
    )


class DocumentStore:
    def __init__(self, default_folder: Path, upload_folder: Path):
        self.default_folder = Path(default_folder)
        self.upload_folder = Path(upload_folder)
        self.documents: dict[str, Document] = {}
        self.hashes: dict[str, str] = {}
        self.revision = 0
        self._load_folder(self.default_folder, removable=False)
        self._load_folder(self.upload_folder, removable=True)

    def _load_folder(self, folder: Path, removable: bool):
        if not folder.exists():
            return
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".md", ".txt", ".pdf"}:
                continue
            try:
                document = parse_document_bytes(
                    path.name,
                    path.read_bytes(),
                    str(path),
                    removable=removable,
                )
            except DocumentStoreError as exc:
                LOGGER.warning("Skipping invalid document %s: %s", path.name, exc)
                continue
            if document.content_hash in self.hashes:
                LOGGER.warning("Skipping duplicate document %s", path.name)
                continue
            document_id = document.id
            suffix = 2
            while document_id in self.documents:
                document_id = f"{document.id}-{suffix}"
                suffix += 1
            document = Document(
                id=document_id,
                title=document.title,
                format=document.format,
                source=document.source,
                pages=document.pages,
                content_hash=document.content_hash,
                removable=document.removable,
            )
            self.documents[document_id] = document
            self.hashes[document.content_hash] = document_id

    def add_file(self, filename: str, data: bytes) -> Document:
        document = parse_document_bytes(
            filename,
            data,
            str(self.upload_folder / Path(filename).name),
            removable=True,
        )
        if document.content_hash in self.hashes:
            raise DuplicateDocumentError("This document has already been indexed.")
        document_id = document.id
        suffix = 2
        while document_id in self.documents:
            document_id = f"{document.id}-{suffix}"
            suffix += 1
        document = Document(
            id=document_id,
            title=document.title,
            format=document.format,
            source=document.source,
            pages=document.pages,
            content_hash=document.content_hash,
            removable=True,
        )
        self.upload_folder.mkdir(parents=True, exist_ok=True)
        target = self.upload_folder / Path(filename).name
        if target.exists():
            target = self.upload_folder / f"{document_id}-{Path(filename).name}"
        try:
            target.write_bytes(data)
        except OSError as exc:
            raise DocumentStoreError("Could not save uploaded document.") from exc
        document = Document(
            id=document.id,
            title=document.title,
            format=document.format,
            source=str(target),
            pages=document.pages,
            content_hash=document.content_hash,
            removable=True,
        )
        self.documents[document.id] = document
        self.hashes[document.content_hash] = document.id
        self.revision += 1
        return document

    def remove_document(self, document_id: str) -> None:
        document = self.documents.get(document_id)
        if document is None:
            raise DocumentStoreError("Document not found.")
        if document.removable:
            try:
                Path(document.source).unlink(missing_ok=True)
            except OSError as exc:
                raise DocumentStoreError("Could not remove uploaded document.") from exc
        del self.documents[document_id]
        self.hashes.pop(document.content_hash, None)
        self.revision += 1

    def list_documents(self) -> list[dict[str, Any]]:
        return [
            {
                "id": document.id,
                "title": document.title,
                "format": document.format,
                "source": Path(document.source).name,
                "page_count": len(document.pages),
                "removable": document.removable,
            }
            for document in sorted(self.documents.values(), key=lambda item: item.id)
        ]

    def to_docs(self) -> dict[str, tuple[Sentence, ...]]:
        docs: dict[str, tuple[Sentence, ...]] = {}
        for document in self.documents.values():
            sentences: list[Sentence] = []
            sentence_number = 1
            for page in document.pages:
                parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", page.text)
                for part in parts:
                    text = part.strip()
                    if not text:
                        continue
                    sentences.append(
                        Sentence(
                            f"{document.id}:s{sentence_number}",
                            document.id,
                            document.title,
                            text,
                            source=document.source,
                            page=page.number,
                            format=document.format,
                        )
                    )
                    sentence_number += 1
            if sentences:
                docs[document.id] = tuple(sentences)
        return docs

    def passages(self, document_id: str) -> list[dict[str, Any]]:
        document = self.documents.get(document_id)
        if document is None:
            raise DocumentStoreError("Document not found.")
        sentences = self.to_docs().get(document_id, ())
        return [
            {
                "id": sentence.id,
                "text": sentence.text,
                "page": sentence.page,
                "format": sentence.format,
            }
            for sentence in sentences
        ]
