"""Exploratory TF-IDF variants with a fixed tie order at the max_features cut-off (protocol Amendment 9).

The frozen TF-IDF keeps the 20000 terms with the largest total counts. Terms that tie at the cut-off are chosen by
a sort inside scikit-learn whose tie order can differ between machines. These variants choose the 20000 terms by
total count and break ties by alphabetical order (ascending or descending). Every other parameter is the frozen one.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from codes import hr_core


def select_vocabulary(texts: list[str], order: str, max_features: int | None = None,
                      ngram_range: tuple[int, int] | None = None) -> list[str]:
    """Return the selected terms, sorted alphabetically: largest total counts first, ties by `order` (asc or desc)."""
    if order not in ("asc", "desc"):
        raise ValueError(f"Unknown tie order: {order}")
    limit = hr_core.TFIDF_PARAMS["max_features"] if max_features is None else max_features
    grams = hr_core.TFIDF_PARAMS["ngram_range"] if ngram_range is None else ngram_range
    counter = CountVectorizer(ngram_range=grams)
    totals = np.asarray(counter.fit_transform(texts).sum(axis=0)).ravel()
    terms = counter.get_feature_names_out()
    positions = sorted(range(len(terms)), key=lambda i: terms[i], reverse=(order == "desc"))
    positions.sort(key=lambda i: -int(totals[i]))  # stable: equal totals keep the alphabetical order chosen above
    return sorted(str(terms[i]) for i in positions[:limit])


class TieOrderTfidfRetriever:
    """Frozen TF-IDF (word 1-2 grams, sublinear tf, cosine) with a deterministic tie order for the vocabulary cut-off."""

    def __init__(self, records: list[dict[str, Any]], order: str, max_features: int | None = None):
        texts = [record["text"] for record in records]
        vocabulary = select_vocabulary(texts, order, max_features)
        params = {key: value for key, value in hr_core.TFIDF_PARAMS.items() if key != "max_features"}
        self.records = records
        self.vectorizer = TfidfVectorizer(vocabulary=vocabulary, **params)
        self.matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return the highest cosine scores with the same deterministic tie ordering as the frozen retriever."""
        q = self.vectorizer.transform([query])
        return hr_core._ranked(self.records, (self.matrix @ q.T).toarray().ravel(), top_k)
