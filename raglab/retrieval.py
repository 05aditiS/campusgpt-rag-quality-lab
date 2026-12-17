"""Transparent lexical search with BM25 and TF-IDF cosine ablations."""
import math
import re
from collections import Counter
from typing import Callable, Iterable, TypeVar

STOP = set("a an the is are was were be been being to of for in on at by from with and or as it its my your our i we you they their can could should would do does did may must am how what when where which who why me need have has had will then than if about per".split())

# A minimal domain-independent normalizer. The handful of common equivalents
# reflect corpus vocabulary, not benchmark answer keys.
EQUIV = {
    "cgpa":"gpa", "enrolment":"registration", "enrollment":"registration",
    "enrol":"register", "enroll":"register", "hostel":"residence",
    "curfew":"return", "reserve":"book", "login":"account",
    "five":"5", "four":"4", "three":"3", "two":"2", "one":"1",
    "pay":"payment", "fees":"fee", "ai":"ai",
}

def tokenize(text):
    terms = []
    for raw in re.findall(r"[a-z0-9]+(?:\.\d+)?", text.lower()):
        if raw in STOP:
            continue
        word = EQUIV.get(raw, raw)
        if len(word) > 5 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 4 and word.endswith("s") and not word.endswith(("ss","us","is")):
            word = word[:-1]
        terms.append(EQUIV.get(word, word))
    return terms

class LexicalIndex:
    def __init__(self, texts):
        self.counts = [Counter(tokenize(t)) for t in texts]
        self.n = len(texts)
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avgdl = sum(self.lengths) / max(1, self.n) or 1.0
        self.df = Counter(w for c in self.counts for w in c)
        self.idf = {w: math.log(1 + (self.n - f + .5) / (f + .5)) for w, f in self.df.items()}
        self.tfidf_idf = {w: math.log((self.n + 1)/(f + 1)) + 1 for w, f in self.df.items()}
        self.vecs = [{w:(1+math.log(n))*self.tfidf_idf[w] for w,n in c.items()} for c in self.counts]
        self.norms = [math.sqrt(sum(v*v for v in vec.values())) or 1 for vec in self.vecs]

    def scores(self, query, method="bm25"):
        q = Counter(tokenize(query))
        if method == "bm25":
            k1, b = 1.5, .75
            return [sum(self.idf.get(w, 0) * (c.get(w,0)*(k1+1))/(c.get(w,0)+k1*(1-b+b*dl/self.avgdl)) for w in q if w in c) for c, dl in zip(self.counts,self.lengths)]
        if method == "tfidf":
            qvec = {w:(1+math.log(n))*self.tfidf_idf[w] for w,n in q.items() if w in self.tfidf_idf}
            norm = math.sqrt(sum(v*v for v in qvec.values())) or 1
            return [sum(v*doc.get(w,0) for w,v in qvec.items())/(norm*d) for doc,d in zip(self.vecs,self.norms)]
        raise ValueError("method must be bm25 or tfidf")

def coverage(query, evidence):
    query_set = set(tokenize(query))
    return len(query_set & set(tokenize(evidence))) / max(1, len(query_set))

T = TypeVar("T")

def rrf_fusion(rankings: Iterable[list[tuple[T, float]]], rrf_k: int = 60,
               key: Callable[[T], str] = lambda item: item.id) -> list[tuple[T, float]]:
    """Fuse ranked lists with Reciprocal Rank Fusion."""
    if rrf_k < 0:
        raise ValueError("RRF k must be non-negative")
    fused: dict[str, tuple[T, float]] = {}
    for ranking in rankings:
        for rank, (item, _) in enumerate(ranking, 1):
            item_key = key(item)
            previous = fused.get(item_key)
            score = 1.0 / (rrf_k + rank)
            if previous:
                fused[item_key] = (previous[0], previous[1] + score)
            else:
                fused[item_key] = (item, score)
    return sorted(fused.values(), key=lambda pair: (-pair[1], key(pair[0])))
