"""Замена матерных слов на заглушки по словарю."""

import re

from .lemmatizer import SwearLemmaDetector


class DictionaryReplacer:
    """Замена слов из словаря грубых слов на placeholder."""

    def __init__(self, swear_words_set: set, replacement: str = "***",
                 use_lemma: bool = True):
        self.swear_words_set = swear_words_set
        self.replacement = replacement
        self.use_lemma = use_lemma
        if use_lemma:
            self._detector = SwearLemmaDetector(swear_words_set)

    def replace(self, text: str) -> str:
        tokens = text.split()
        result = []
        for token in tokens:
            clean = re.sub(r"[^\w]", "", token.lower())
            if self.use_lemma:
                is_bad = self._detector.is_swear(clean)
            else:
                is_bad = clean in self.swear_words_set
            if is_bad:
                result.append(self.replacement)
            else:
                result.append(token)
        return " ".join(result)

    def replace_batch(self, texts: list[str]) -> list[str]:
        return [self.replace(t) for t in texts]
