"""Hybrid search index mirroring Azure AI Search semantics, locally.

An index is declared in config (fields, a vector profile, a semantic
configuration). Documents are chunked; each chunk is scored three ways:
  * keyword score  - Okapi BM25 over chunk text (the "full-text" leg)
  * vector score   - TF-IDF cosine (stands in for the embeddings profile)
  * semantic score - best sentence-level cosine (stands in for the semantic
                     ranker re-score)
Keyword and vector rankings are fused with reciprocal rank fusion, then the
semantic score re-ranks the fused list, as Azure AI Search hybrid + semantic
ranking does.
"""
import json
import math
import os
from collections import Counter

from .text import content_tokens, sentences, tokens

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config() -> dict:
    with open(os.path.join(ROOT, "config", "azure_config.json")) as f:
        return json.load(f)


def parse_doc(path: str) -> dict:
    with open(path) as f:
        raw = f.read()
    meta = {}
    body = raw
    if raw.startswith("---"):
        _, fm, body = raw.split("---", 2)
        for line in fm.strip().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    return {"id": meta.get("id", os.path.basename(path)),
            "title": meta.get("title", ""), "category": meta.get("category", ""),
            "body": body.strip()}


class Chunk:
    def __init__(self, doc_id, title, category, idx, text):
        self.doc_id, self.title, self.category = doc_id, title, category
        self.idx, self.text = idx, text
        self.toks = content_tokens(text)
        self.tf = Counter(self.toks)


class SearchIndex:
    def __init__(self, corpus_dir=None, config=None):
        self.config = config or load_config()
        corpus_dir = corpus_dir or os.path.join(ROOT, "data", "corpus")
        self.docs = [parse_doc(os.path.join(corpus_dir, p))
                     for p in sorted(os.listdir(corpus_dir)) if p.endswith(".md")]
        self.chunks: list[Chunk] = []
        for doc in self.docs:
            sents = sentences(doc["body"])
            for i in range(0, len(sents), 2):  # 2-sentence chunks
                self.chunks.append(Chunk(doc["id"], doc["title"], doc["category"],
                                         len(self.chunks), " ".join(sents[i:i + 2])))
        n = len(self.chunks)
        df = Counter()
        for ch in self.chunks:
            for t in set(ch.toks):
                df[t] += 1
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.avgdl = sum(len(c.toks) for c in self.chunks) / max(n, 1)
        # TF-IDF vectors (sparse dicts) for the vector leg
        self.vectors = []
        for ch in self.chunks:
            vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in ch.tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.vectors.append({t: v / norm for t, v in vec.items()})

    def _bm25(self, qtoks, ch: Chunk, k1=1.5, b=0.75) -> float:
        score = 0.0
        dl = len(ch.toks) or 1
        for t in qtoks:
            f = ch.tf.get(t, 0)
            if f:
                score += self.idf.get(t, 0.0) * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
        return score

    @staticmethod
    def _cosine(qvec, dvec) -> float:
        if len(qvec) > len(dvec):
            qvec, dvec = dvec, qvec
        return sum(v * dvec.get(t, 0.0) for t, v in qvec.items())

    def _query_vector(self, qtoks):
        tf = Counter(qtoks)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        cfg = self.config["search"]
        top_k = top_k or cfg["top_k"]
        qtoks = content_tokens(query)
        if not qtoks:
            return []
        qvec = self._query_vector(qtoks)
        bm = {ch.idx: self._bm25(qtoks, ch) for ch in self.chunks}
        vec = {ch.idx: self._cosine(qvec, self.vectors[ch.idx]) for ch in self.chunks}
        bm_rank = {idx: r for r, idx in enumerate(sorted(bm, key=bm.get, reverse=True))}
        vec_rank = {idx: r for r, idx in enumerate(sorted(vec, key=vec.get, reverse=True))}
        k = cfg["hybrid"]["rrf_k"]
        results = []
        for ch in self.chunks:
            rrf = (cfg["hybrid"]["keyword_weight"] / (k + bm_rank[ch.idx])
                   + cfg["hybrid"]["vector_weight"] / (k + vec_rank[ch.idx]))
            sem = max((self._cosine(qvec, self._query_vector(content_tokens(s)))
                       for s in sentences(ch.text)), default=0.0)
            results.append({"chunk": ch, "bm25": bm[ch.idx], "vector": vec[ch.idx],
                            "rrf": rrf, "semantic": sem})
        rrf_max = max(r["rrf"] for r in results) or 1.0
        for r in results:
            r["score"] = 0.6 * (r["rrf"] / rrf_max) + 0.4 * r["semantic"]
            # Absolute relevance (not rank-relative): used by the abstention
            # gate, since the top-ranked chunk is not necessarily relevant.
            r["confidence"] = 0.5 * r["vector"] + 0.5 * r["semantic"]
        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:top_k]
