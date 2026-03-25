"""PlaceholderMasker — replaces PII spans with [ENTITY_TYPE] tags."""

from __future__ import annotations

from typing import List

from task1_pii_detection.pii_span import PIISpan


class PlaceholderMasker:
    """Replace each detected PII span with an EN placeholder tag like [PERSON]."""

    def mask(self, text: str, spans: List[PIISpan]) -> str:
        """Return *text* with every PII span replaced by ``[ENTITY_TYPE]``.

        Spans are processed right-to-left (descending ``start``) so that
        earlier offsets remain valid after each substitution.
        """
        sorted_spans = sorted(spans, key=lambda s: s.start, reverse=True)
        result = text
        for span in sorted_spans:
            tag = f"[{span.entity_type}]"
            result = result[:span.start] + tag + result[span.end:]
        return result
