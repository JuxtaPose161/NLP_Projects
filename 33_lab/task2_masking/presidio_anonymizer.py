"""PresidioAnonymizer — wraps Microsoft Presidio's AnonymizerEngine."""

from __future__ import annotations

from typing import List

from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import RecognizerResult, OperatorConfig

from task1_pii_detection.pii_span import PIISpan


class PresidioAnonymizer:
    """Anonymize text using Presidio's AnonymizerEngine.

    Supports two operator modes:

    * ``'replace'`` — replaces PII with ``<ENTITY_TYPE>`` tags.
    * ``'hash'``    — replaces PII with its SHA-256 hash.
    """

    def __init__(self) -> None:
        self.engine = AnonymizerEngine()

    # ------------------------------------------------------------------
    @staticmethod
    def _to_recognizer_results(
        spans: List[PIISpan],
    ) -> List[RecognizerResult]:
        """Convert internal PIISpan objects to Presidio RecognizerResult."""
        return [
            RecognizerResult(
                entity_type=span.entity_type,
                start=span.start,
                end=span.end,
                score=span.score,
            )
            for span in spans
        ]

    # ------------------------------------------------------------------
    def mask(
        self,
        text: str,
        spans: List[PIISpan],
        operator: str = "replace",
    ) -> str:
        """Anonymize *text* given detected PII *spans*.

        Parameters
        ----------
        text : str
            The original text.
        spans : list[PIISpan]
            Detected PII spans (from any detector).
        operator : str
            ``'replace'`` (default) or ``'hash'``.

        Returns
        -------
        str
            The anonymized text.
        """
        recognizer_results = self._to_recognizer_results(spans)

        if operator == "hash":
            operators = {
                "DEFAULT": OperatorConfig("hash", {"hash_type": "sha256"})
            }
        else:
            operators = {"DEFAULT": OperatorConfig("replace")}

        result = self.engine.anonymize(
            text=text,
            analyzer_results=recognizer_results,
            operators=operators,
        )
        return result.text
