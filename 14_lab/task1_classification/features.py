"""Извлечение признаков для классификации токсичных комментариев."""

import re
import sys
import os

import numpy as np
import pandas as pd
import scipy.sparse
from sklearn.feature_extraction.text import TfidfVectorizer

_PARENT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from task2_paraphrasing.lemmatizer import SwearLemmaDetector


class FeatureExtractor:
    """TF-IDF + признаки на основе словаря грубых слов."""

    def __init__(
        self,
        swear_words_set: set,
        max_features: int = 30_000,
        ngram_range: tuple = (1, 2),
        use_lemma: bool = True,
    ):
        self.swear_words_set = swear_words_set
        self.use_lemma = use_lemma
        if use_lemma:
            self._detector = SwearLemmaDetector(swear_words_set)
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, texts: pd.Series) -> "FeatureExtractor":
        self.tfidf.fit(texts.fillna(""))
        self._fitted = True
        return self

    def transform(self, texts: pd.Series) -> scipy.sparse.csr_matrix:
        texts = texts.fillna("")
        tfidf_matrix = self.tfidf.transform(texts)
        dict_features = self._extract_dict_features(texts)
        return scipy.sparse.hstack([tfidf_matrix, dict_features], format="csr")

    def fit_transform(self, texts: pd.Series) -> scipy.sparse.csr_matrix:
        self.fit(texts)
        return self.transform(texts)

    def _extract_dict_features(self, texts: pd.Series) -> scipy.sparse.csr_matrix:
        """6 признаков: swear_count, swear_ratio, has_swear,
        text_length, exclamation_count, caps_ratio."""
        rows = []
        for text in texts:
            tokens = text.split()
            n_tokens = len(tokens) if tokens else 1
            clean_tokens = [re.sub(r"[^\w]", "", t.lower()) for t in tokens]
            if self.use_lemma:
                swear_count = sum(1 for t in clean_tokens if t and self._detector.is_swear(t))
            else:
                swear_count = sum(1 for t in clean_tokens if t in self.swear_words_set)
            text_len = len(text)
            alpha_chars = [c for c in text if c.isalpha()]
            n_alpha = len(alpha_chars) if alpha_chars else 1
            caps_count = sum(1 for c in alpha_chars if c.isupper())
            rows.append([
                swear_count,
                swear_count / n_tokens,
                int(swear_count > 0),
                text_len,
                text.count("!"),
                caps_count / n_alpha,
            ])
        return scipy.sparse.csr_matrix(np.array(rows, dtype=np.float64))
