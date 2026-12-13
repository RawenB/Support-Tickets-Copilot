"""How familiar is a ticket? Its highest TF-IDF cosine similarity to any training ticket.

The classifiers are excellent on paraphrases of tickets they have seen (macro F1 ~0.96) and
much weaker on genuinely new tickets (~0.48 queue / ~0.55 priority), yet they still report
high confidence on many of those. ``NoveltyScorer`` is stored on every trained model so the
same similarity used for the "novel" evaluation slice is available at serving time, and the
review flag can send unfamiliar tickets to a human (see ``copilot.routing.review``).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class NoveltyScorer:
    """Max cosine similarity of a text to a fixed reference set (1 = seen before, 0 = new)."""

    def __init__(self, *, min_df: int = 2, batch_size: int = 1024):
        self.min_df = int(min_df)
        self.batch_size = int(batch_size)

    def fit(self, reference_texts: Sequence[str]) -> "NoveltyScorer":
        texts = [str(text) for text in reference_texts]
        self.vectorizer_ = TfidfVectorizer(sublinear_tf=True, min_df=self.min_df).fit(texts)
        self.reference_ = self.vectorizer_.transform(texts).T.tocsr()
        return self

    def similarity(self, texts: Sequence[str]) -> np.ndarray:
        matrix = self.vectorizer_.transform([str(text) for text in texts])
        best = np.zeros(matrix.shape[0])
        for start in range(0, matrix.shape[0], self.batch_size):
            block = matrix[start : start + self.batch_size] @ self.reference_
            if block.shape[1]:
                best[start : start + self.batch_size] = block.max(axis=1).toarray().ravel()
        return best
