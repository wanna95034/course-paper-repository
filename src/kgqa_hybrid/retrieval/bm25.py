"""Lightweight bilingual Okapi BM25 retriever (zero external dependencies) for strong IR baselines."""

from __future__ import annotations

import math
import re
from collections import Counter

from kgqa_hybrid.graph import EvidenceDoc

_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9\-_]*|[\u4e00-\u9fff]")


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize mixed English/Chinese text using word tokens + Chinese character bigrams."""
    raw = _TOKEN_RE.findall((text or "").lower())
    tokens: list[str] = []
    zh_run: list[str] = []
    for tok in raw:
        if len(tok) == 1 and "\u4e00" <= tok <= "\u9fff":
            zh_run.append(tok)
            tokens.append(tok)
            if len(zh_run) >= 2:
                tokens.append(zh_run[-2] + zh_run[-1])
        else:
            zh_run.clear()
            if len(tok) >= 2:
                tokens.append(tok)
    return tokens


class BM25Retriever:
    """Standard Okapi BM25 index over EvidenceDoc objects."""

    def __init__(self, docs: list[EvidenceDoc], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = float(k1)
        self.b = float(b)
        self.n_docs = len(docs)
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for d in docs:
            toks = tokenize_bilingual(f"{d.paper_title} {d.text}")
            tf = Counter(toks)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf:
                df[term] += 1

        self.avgdl = (sum(self._doc_lens) / max(1, self.n_docs)) if self.n_docs else 1.0
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        q_toks = tokenize_bilingual(query)
        if not q_toks:
            return [0.0] * self.n_docs
        scores = [0.0] * self.n_docs
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl
        idf_get = self._idf.get
        for i, tf in enumerate(self._doc_tfs):
            dl = self._doc_lens[i]
            denom_base = k1 * (1.0 - b + b * dl / avgdl)
            s = 0.0
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f > 0:
                    s += idf_get(qt, 0.0) * (f * (k1 + 1.0)) / (f + denom_base)
            scores[i] = s
        return scores
