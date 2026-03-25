"""Transformers NER-based PII detector (dslim/bert-base-NER)."""

from __future__ import annotations

from typing import List

from transformers import pipeline

from .pii_span import PIISpan


class TransformersNERDetector:
    """Detects PII using the ``dslim/bert-base-NER`` token-classification model.

    Mapping:
        PER -> PERSON

    The model (~400 MB) is downloaded on first use and cached in
    ``./models_cache/``.
    """

    MODEL_NAME = "dslim/bert-base-NER"
    CACHE_DIR = "./models_cache/"

    ENTITY_MAP = {
        "PER": "PERSON",
    }

    def __init__(self, score_threshold: float = 0.8) -> None:
        self.score_threshold = score_threshold
        self.pipe = pipeline(
            "token-classification",
            model=self.MODEL_NAME,
            aggregation_strategy="simple",
            model_kwargs={"cache_dir": self.CACHE_DIR},
            tokenizer=self.MODEL_NAME,
        )

    def detect(self, text: str) -> List[PIISpan]:
        """Detect PII spans in *text* via dslim/bert-base-NER."""
        results = self.pipe(text)
        spans: List[PIISpan] = []
        for r in results:
            # The aggregation strategy returns entity_group
            group = r.get("entity_group", "")
            mapped = self.ENTITY_MAP.get(group)
            if mapped is not None:
                spans.append(
                    PIISpan(
                        start=r["start"],
                        end=r["end"],
                        entity_type=mapped,
                        text=text[r["start"] : r["end"]],
                        score=float(r["score"]),
                    )
                )
        spans.sort(key=lambda s: s.start)
        return spans

    def detect_batch(self, texts: List[str]) -> List[List[PIISpan]]:
        """Run detection on a list of texts."""
        return [self.detect(t) for t in texts]
