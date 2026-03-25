"""Presidio-based PII detector."""

from __future__ import annotations

from typing import List

from presidio_analyzer import AnalyzerEngine

from .pii_span import PIISpan


class PresidioPIIDetector:
    """Detects PII using Microsoft Presidio Analyzer.

    Mapping from Presidio entity types to project types:
        PERSON        -> PERSON
        EMAIL_ADDRESS -> EMAIL
        PHONE_NUMBER  -> PHONE
        LOCATION      -> ADDRESS
        URL           -> URL
    """

    ENTITY_MAP = {
        "PERSON": "PERSON",
        "EMAIL_ADDRESS": "EMAIL",
        "PHONE_NUMBER": "PHONE",
        "LOCATION": "ADDRESS",
        "URL": "URL",
    }

    def __init__(self, score_threshold: float = 0.4) -> None:
        self.score_threshold = score_threshold
        self.analyzer = AnalyzerEngine()
        # Presidio entity types we ask for
        self._presidio_entities = list(self.ENTITY_MAP.keys())

    def detect(self, text: str) -> List[PIISpan]:
        """Detect PII spans in *text* via Presidio."""
        results = self.analyzer.analyze(
            text=text,
            entities=self._presidio_entities,
            language="en",
            score_threshold=self.score_threshold,
        )
        spans: List[PIISpan] = []
        for r in results:
            mapped = self.ENTITY_MAP.get(r.entity_type)
            if mapped is not None:
                spans.append(
                    PIISpan(
                        start=r.start,
                        end=r.end,
                        entity_type=mapped,
                        text=text[r.start : r.end],
                        score=r.score,
                    )
                )
        spans.sort(key=lambda s: s.start)
        return spans

    def detect_batch(self, texts: List[str]) -> List[List[PIISpan]]:
        """Run detection on a list of texts."""
        return [self.detect(t) for t in texts]
