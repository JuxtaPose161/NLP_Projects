"""spaCy NER-based PII detector (en_core_web_lg)."""

from __future__ import annotations

from typing import List

import spacy

from .pii_span import PIISpan


class NERPIIDetector:
    """Detects PII using spaCy named-entity recognition.

    Uses the ``en_core_web_lg`` model and maps:
        PERSON -> PERSON
        ORG    -> PERSON
    """

    ENTITY_MAP = {
        "PERSON": "PERSON",
        "ORG": "PERSON"
    }

    def __init__(self) -> None:
        self.nlp = spacy.load("en_core_web_lg")

    def detect(self, text: str) -> List[PIISpan]:
        """Detect PII spans in *text* via spaCy NER."""
        doc = self.nlp(text)
        spans: List[PIISpan] = []
        for ent in doc.ents:
            mapped = self.ENTITY_MAP.get(ent.label_)
            if mapped is not None:
                spans.append(
                    PIISpan(
                        start=ent.start_char,
                        end=ent.end_char,
                        entity_type=mapped,
                        text=ent.text,
                        score=1.0,
                    )
                )
        return spans

    def detect_batch(self, texts: List[str]) -> List[List[PIISpan]]:
        """Run detection on a list of texts using spaCy pipe for efficiency."""
        results: List[List[PIISpan]] = []
        for doc in self.nlp.pipe(texts):
            spans: List[PIISpan] = []
            for ent in doc.ents:
                mapped = self.ENTITY_MAP.get(ent.label_)
                if mapped is not None:
                    spans.append(
                        PIISpan(
                            start=ent.start_char,
                            end=ent.end_char,
                            entity_type=mapped,
                            text=ent.text,
                            score=1.0,
                        )
                    )
            results.append(spans)
        return results
