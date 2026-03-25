"""Лемматизация для обнаружения грубых слов по общей лемме."""

import re

import pymorphy3


class SwearLemmaDetector:
    """Определяет грубые слова по совпадению лемм со словарём."""

    def __init__(self, swear_words_set: set):
        self.morph = pymorphy3.MorphAnalyzer()
        self.swear_lemmas = set()
        for word in swear_words_set:
            parsed = self.morph.parse(word)
            if parsed:
                self.swear_lemmas.add(parsed[0].normal_form)

    def _lemma(self, word: str) -> str:
        parsed = self.morph.parse(word)
        return parsed[0].normal_form if parsed else word

    def is_swear(self, word: str) -> bool:
        """Проверить, является ли слово (или его лемма) грубым."""
        clean = re.sub(r"[^\w]", "", word.lower())
        if not clean:
            return False
        return self._lemma(clean) in self.swear_lemmas

    def find_swears(self, text: str) -> list[tuple[str, str]]:
        """Вернуть список (token, lemma) для всех матерных слов в тексте."""
        result = []
        for token in text.split():
            clean = re.sub(r"[^\w]", "", token.lower())
            if not clean:
                continue
            lemma = self._lemma(clean)
            if lemma in self.swear_lemmas:
                result.append((token, lemma))
        return result
