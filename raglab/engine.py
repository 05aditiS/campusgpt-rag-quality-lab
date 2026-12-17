"""Retrieve passages, select evidence, abstain conservatively, cite exact sentences."""
from dataclasses import dataclass, asdict
from pathlib import Path
from .corpus import load_corpus, make_chunks, DEFAULT_CORPUS
from .retrieval import LexicalIndex, coverage, rrf_fusion, tokenize

@dataclass(frozen=True)
class Config:
    method: str = "bm25"
    chunk_size: int = 2
    top_k: int = 2
    min_coverage: float = .46
    max_claims: int = 2
    chunk_overlap: int = 0
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rerank: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_pool_size: int = 20
    rrf_k: int = 60

    def __post_init__(self):
        if self.method not in {"bm25","tfidf","semantic","hybrid"} or not 1 <= self.chunk_size <= 8 or not 0 <= self.chunk_overlap < self.chunk_size or not 1 <= self.top_k <= 20 or not 0 <= self.min_coverage <= 1 or not 1 <= self.max_claims <= 5 or not 1 <= self.rerank_pool_size <= 100 or not 0 <= self.rrf_k <= 1000:
            raise ValueError("Invalid retrieval configuration")

class Engine:
    def __init__(self, config=Config(), folder=DEFAULT_CORPUS,
                 embedding_index=None, reranker=None, embedding_cache_dir=None,
                 docs=None):
        self.config = config
        self.docs = docs if docs is not None else load_corpus(folder)
        self.chunks = make_chunks(self.docs, config.chunk_size, config.chunk_overlap)
        self.sentences = [s for group in self.docs.values() for s in group]
        self.by_id = {s.id:s for s in self.sentences}
        self.chunk_index = LexicalIndex([c.title + " " + c.text for c in self.chunks])
        self.sentence_index = LexicalIndex([s.text for s in self.sentences])
        self.sentence_position = {s.id:i for i,s in enumerate(self.sentences)}
        self._embedding_index = embedding_index
        self._reranker = reranker
        self.embedding_cache_dir = (
            Path(embedding_cache_dir) if embedding_cache_dir else
            Path(__file__).resolve().parents[1] / "data" / ".embedding-cache"
        )

    def _get_embedding_index(self):
        if self._embedding_index is None:
            from .semantic import EmbeddingIndex
            self._embedding_index = EmbeddingIndex(
                [chunk.text for chunk in self.chunks],
                [chunk.id for chunk in self.chunks],
                self.config.semantic_model,
                cache_dir=self.embedding_cache_dir,
            )
        return self._embedding_index

    def _get_reranker(self):
        if self._reranker is None:
            from .semantic import CrossEncoderReranker
            self._reranker = CrossEncoderReranker(self.config.reranker_model)
        return self._reranker

    def _semantic_ranked(self):
        ranked_ids = self._get_embedding_index().rank(
            self._current_question, top_k=len(self.chunks)
        )
        by_id = {chunk.id:chunk for chunk in self.chunks}
        return [(by_id[chunk_id], score) for chunk_id, score in ranked_ids]

    def _rerank(self, question, ranked):
        pool = ranked[:max(self.config.top_k, self.config.rerank_pool_size)]
        reranked = self._get_reranker().rank(question, [item for item, _ in pool])
        return reranked

    def retrieve(self, question):
        if self.config.method in {"bm25","tfidf"}:
            scores = self.chunk_index.scores(question, self.config.method)
            ranked = sorted(zip(self.chunks, scores), key=lambda x: (-x[1], x[0].id))
            ranked = [(chunk, score) for chunk, score in ranked if score > 0]
        else:
            self._current_question = question
            semantic = self._semantic_ranked()
            if self.config.method == "semantic":
                ranked = semantic
            else:
                scores = self.chunk_index.scores(question, "bm25")
                lexical = sorted(zip(self.chunks, scores), key=lambda x: (-x[1], x[0].id))
                ranked = rrf_fusion([lexical, semantic], self.config.rrf_k)
        if self.config.rerank:
            ranked = self._rerank(question, ranked)
        return ranked[:self.config.top_k]

    def answer(self, question):
        if not isinstance(question,str) or not question.strip() or len(question)>500:
            raise ValueError("Enter a question of 1 to 500 characters.")
        question = question.strip()
        retrieved = self.retrieve(question)
        results = [{"id":c.id,"doc_id":c.doc_id,"title":c.title,"text":c.text,"score":round(v,4)} for c,v in retrieved]
        candidates = {s.id:s for c,_ in retrieved for s in c.sentences}
        sentence_method = self.config.method if self.config.method in {"bm25","tfidf"} else "bm25"
        sent_scores = self.sentence_index.scores(question,sentence_method)
        ranked = sorted(candidates.values(),key=lambda s:(-sent_scores[self.sentence_position[s.id]],s.id))
        selected = []
        if ranked and sent_scores[self.sentence_position[ranked[0].id]] > 0:
            first = ranked[0]
            selected = [first]
            top_score = sent_scores[self.sentence_position[first.id]]
            query_terms = set(tokenize(question))
            covered = set(tokenize(first.text))
            remaining = query_terms - covered
            # Add evidence if it contributes missing query terms, or is strongly
            # related in the same document (e.g. the next sentence of a rule).
            for s in ranked[1:]:
                if len(selected)>=self.config.max_claims:
                    break
                score = sent_scores[self.sentence_position[s.id]]
                new = len(set(tokenize(s.text)) & remaining)
                same_doc = s.doc_id == first.doc_id
                if score >= top_score*.48 and ((new>=1 and score>=top_score*.65) or (same_doc and score>=top_score*.80)):
                    selected.append(s)
                    remaining -= set(tokenize(s.text))
        combined = " ".join(s.text for s in selected)
        cov = coverage(question, combined)
        accepted = bool(selected) and cov >= self.config.min_coverage and len(set(tokenize(question)) & set(tokenize(combined))) >= 2
        claims = [{"text":s.text,"quote":s.text,"source_id":s.id,"doc_id":s.doc_id,"title":s.title} for s in selected] if accepted else []
        return {
            "question":question,"mode":"extractive","abstained":not accepted,
            "answer": " ".join(f"{s['text']} [{i}]" for i,s in enumerate(claims,1)) if accepted else "I could not find enough supporting evidence in the policy documents.",
            "claims":claims,"retrieved":results,"coverage":round(cov,4),"config":asdict(self.config),
            "trace":{
                "retrieval_method":self.config.method,
                "chunk_size":self.config.chunk_size,
                "chunk_overlap":self.config.chunk_overlap,
                "top_k":self.config.top_k,
                "rerank":self.config.rerank,
                "retrieved_passages":len(results),
                "selected_claims":len(claims),
                "coverage":round(cov,4),
                "decision":"answered" if accepted else "abstained",
                "reason":"coverage_and_term_support" if accepted else "insufficient_support",
            },
        }
