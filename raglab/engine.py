"""Retrieve passages, select evidence, abstain conservatively, cite exact sentences."""
from dataclasses import dataclass, asdict
from .corpus import load_corpus, make_chunks, DEFAULT_CORPUS
from .retrieval import LexicalIndex, coverage, tokenize

@dataclass(frozen=True)
class Config:
    method: str = "bm25"
    chunk_size: int = 2
    top_k: int = 2
    min_coverage: float = .46
    max_claims: int = 2

    def __post_init__(self):
        if self.method not in {"bm25","tfidf"} or not 1 <= self.chunk_size <= 8 or not 1 <= self.top_k <= 20 or not 0 <= self.min_coverage <= 1 or not 1 <= self.max_claims <= 5:
            raise ValueError("Invalid retrieval configuration")

class Engine:
    def __init__(self, config=Config(), folder=DEFAULT_CORPUS):
        self.config = config
        self.docs = load_corpus(folder)
        self.chunks = make_chunks(self.docs, config.chunk_size)
        self.sentences = [s for group in self.docs.values() for s in group]
        self.by_id = {s.id:s for s in self.sentences}
        self.chunk_index = LexicalIndex([c.title + " " + c.text for c in self.chunks])
        self.sentence_index = LexicalIndex([s.text for s in self.sentences])
        self.sentence_position = {s.id:i for i,s in enumerate(self.sentences)}

    def retrieve(self, question):
        scores = self.chunk_index.scores(question, self.config.method)
        ranked = sorted(zip(self.chunks, scores), key=lambda x: (-x[1], x[0].id))
        return [(chunk, score) for chunk,score in ranked[:self.config.top_k] if score > 0]

    def answer(self, question):
        if not isinstance(question,str) or not question.strip() or len(question)>500:
            raise ValueError("Enter a question of 1 to 500 characters.")
        question = question.strip()
        retrieved = self.retrieve(question)
        results = [{"id":c.id,"doc_id":c.doc_id,"title":c.title,"text":c.text,"score":round(v,4)} for c,v in retrieved]
        candidates = {s.id:s for c,_ in retrieved for s in c.sentences}
        sent_scores = self.sentence_index.scores(question,self.config.method)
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
            "claims":claims,"retrieved":results,"coverage":round(cov,4),"config":asdict(self.config)
        }
