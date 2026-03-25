"""Оценка качества перефразирования."""

import numpy as np
import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu


class ParaphraseEvaluator:
    """Оценка: BLEU + снижение токсичности (через обученный классификатор)."""

    def __init__(self, classifier=None, feature_extractor=None):
        self.classifier = classifier
        self.feature_extractor = feature_extractor

    def _toxicity_score(self, text: str) -> float | None:
        """Вероятность токсичности текста по классификатору."""
        if self.classifier is None or self.feature_extractor is None:
            return None
        X = self.feature_extractor.transform(pd.Series([text]))
        return float(self.classifier.predict_proba(X)[0, 1])

    @staticmethod
    def _bleu(reference: str, hypothesis: str) -> float:
        ref_tokens = reference.split()
        hyp_tokens = hypothesis.split()
        if not hyp_tokens:
            return 0.0
        smoothie = SmoothingFunction().method1
        return sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smoothie)

    def evaluate(self, original: str, paraphrased: str) -> dict:
        result = {
            "bleu": self._bleu(original, paraphrased),
        }
        tox_orig = self._toxicity_score(original)
        tox_para = self._toxicity_score(paraphrased)
        if tox_orig is not None:
            result["toxicity_original"] = round(tox_orig, 4)
            result["toxicity_paraphrased"] = round(tox_para, 4)
            result["toxicity_reduction"] = round(tox_orig - tox_para, 4)
        return result

    def evaluate_batch(
        self, originals: list[str], paraphrased_list: list[str]
    ) -> pd.DataFrame:
        rows = [
            self.evaluate(orig, para)
            for orig, para in zip(originals, paraphrased_list)
        ]
        return pd.DataFrame(rows)
