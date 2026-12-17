"""Optional Sentence Transformers and FAISS retrieval."""
import hashlib
import json
from pathlib import Path
from typing import Any


class EmbeddingIndex:
    def __init__(self, texts: list[str], ids: list[str], model_name: str,
                 cache_dir: Path | None = None, embedder: Any | None = None,
                 faiss_module: Any | None = None):
        if len(texts) != len(ids):
            raise ValueError("Embedding texts and IDs must have the same length")
        self.texts = texts
        self.ids = ids
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.embedder = embedder
        self.faiss_module = faiss_module
        self._np = None
        self._index = None
        self._embeddings = None

    def _numpy(self):
        if self._np is None:
            import numpy as np
            self._np = np
        return self._np

    def _load_embedder(self):
        if self.embedder is None:
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer(self.model_name)
        return self.embedder

    def _load_faiss(self):
        if self.faiss_module is None:
            import faiss
            self.faiss_module = faiss
        return self.faiss_module

    def _cache_path(self) -> Path | None:
        if not self.cache_dir:
            return None
        payload = json.dumps(
            {"model": self.model_name, "ids": self.ids, "texts": self.texts},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        return self.cache_dir / f"{digest}.npy"

    def _encode(self):
        np = self._numpy()
        cache_path = self._cache_path()
        if cache_path and cache_path.exists():
            embeddings = np.load(cache_path)
        else:
            embedder = self._load_embedder()
            embeddings = np.asarray(
                embedder.encode(
                    self.texts,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_path, embeddings)
        expected = (len(self.texts),)
        if embeddings.ndim != 2 or embeddings.shape[0] != expected[0]:
            raise RuntimeError("Embedding model returned invalid dimensions")
        if embeddings.shape[1] == 0:
            raise RuntimeError("Embedding model returned empty vectors")
        return embeddings

    def _build_index(self):
        np = self._numpy()
        embeddings = self._encode()
        faiss = self._load_faiss()
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(np.asarray(embeddings, dtype=np.float32))
        self._embeddings = embeddings
        self._index = index

    def rank(self, query: str, top_k: int | None = None) -> list[tuple[str, float]]:
        if not self._index:
            self._build_index()
        np = self._numpy()
        embedder = self._load_embedder()
        query_vector = np.asarray(
            embedder.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if query_vector.ndim != 2 or query_vector.shape[1] != self._embeddings.shape[1]:
            raise RuntimeError("Query embedding dimensions do not match the document index")
        limit = len(self.ids) if top_k is None else min(top_k, len(self.ids))
        scores, positions = self._index.search(query_vector, limit)
        return [
            (self.ids[position], float(score))
            for score, position in zip(scores[0], positions[0])
            if position >= 0
        ]


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None

    def rank(self, question: str, candidates: list[Any]) -> list[tuple[Any, float]]:
        if self.model is None:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_name)
        scores = self.model.predict(
            [(question, candidate.text) for candidate in candidates],
            show_progress_bar=False,
        )
        return sorted(
            zip(candidates, (float(score) for score in scores)),
            key=lambda pair: (-pair[1], pair[0].id),
        )
