"""Задание 2: Перефразирование токсичных сообщений."""

from .dictionary_replacer import DictionaryReplacer
from .evaluator import ParaphraseEvaluator
from .lemmatizer import SwearLemmaDetector

# Тяжёлые модели загружаются лениво, чтобы не тянуть гигабайты при импорте
def __getattr__(name):
    if name == "RussianT5Paraphraser":
        from .t5_paraphraser import RussianT5Paraphraser
        return RussianT5Paraphraser
    if name == "RussianT5Detoxifier":
        from .t5_detox import RussianT5Detoxifier
        return RussianT5Detoxifier
    if name == "RuGPTParaphraser":
        from .rugpt_paraphraser import RuGPTParaphraser
        return RuGPTParaphraser
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["DictionaryReplacer", "RussianT5Paraphraser", "RussianT5Detoxifier",
           "RuGPTParaphraser", "ParaphraseEvaluator", "SwearLemmaDetector"]
