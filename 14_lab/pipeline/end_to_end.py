"""End-to-end пайплайн: классификация → перефразирование."""

import os
import sys

import pandas as pd

_PARENT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)


class ContentFilterPipeline:
    """Classify → (if toxic) paraphrase pipeline."""

    def __init__(self, classifier=None, feature_extractor=None,
                 paraphraser=None, threshold: float = 0.5):
        self.classifier = classifier
        self.feature_extractor = feature_extractor
        self._paraphraser = paraphraser
        self.threshold = threshold

    @property
    def paraphraser(self):
        if self._paraphraser is None:
            from task2_paraphrasing import RussianT5Paraphraser
            self._paraphraser = RussianT5Paraphraser()
        return self._paraphraser

    def process(self, text: str) -> dict:
        """Классифицировать текст; если токсичный — перефразировать."""
        X = self.feature_extractor.transform(pd.Series([text]))
        proba = float(self.classifier.predict_proba(X)[0, 1])
        is_toxic = proba >= self.threshold

        result = {
            "original": text,
            "is_toxic": is_toxic,
            "toxicity_score": round(proba, 4),
        }

        if is_toxic:
            variants = self.paraphraser.paraphrase(text)
            result["paraphrase_variants"] = variants
            result["filtered_text"] = variants[0]
        else:
            result["paraphrase_variants"] = []
            result["filtered_text"] = text

        return result

    def process_batch(self, texts: list[str]) -> list[dict]:
        return [self.process(t) for t in texts]
