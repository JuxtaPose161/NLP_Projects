"""Combined (ensemble) PII detector."""

from __future__ import annotations

from typing import List

from .pii_span import PIISpan
from .regex_detector import RegexPIIDetector
from .ner_detector import NERPIIDetector
from .presidio_detector import PresidioPIIDetector


class CombinedPIIDetector:
    """Ensemble detector that merges results from multiple backends.

    By default uses Regex + spaCy NER + Presidio.  Optionally adds the
    Transformers NER detector (``dslim/bert-base-NER``, ~400 MB download).

    Overlapping spans are resolved by keeping the span with the highest score.
    """

    def __init__(self, use_transformers_ner: bool = False) -> None:
        self.detectors = [
            RegexPIIDetector(),
            NERPIIDetector(),
            PresidioPIIDetector(),
        ]
        if use_transformers_ner:
            from .transformers_detector import TransformersNERDetector

            self.detectors.append(TransformersNERDetector())

    # ------------------------------------------------------------------
    # Overlap resolution
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_overlaps(spans: List[PIISpan]) -> List[PIISpan]:
        """Keep the highest-score span among overlapping ones.

        Algorithm:
        1. Sort spans by start position (ties broken by descending score).
        2. Walk through the sorted list; whenever a span overlaps the
           previously kept span, keep the one with the higher score.
        """
        if not spans:
            return []

        spans = sorted(spans, key=lambda s: (s.start, -s.score))

        kept: List[PIISpan] = [spans[0]]
        for span in spans[1:]:
            prev = kept[-1]
            if span.start < prev.end:
                if span.score > prev.score:
                    kept[-1] = span
            else:
                kept.append(span)

        return kept

    # ------------------------------------------------------------------
    # PERSON filtering
    # ------------------------------------------------------------------
    @staticmethod
    def _filter_person_spans(spans: List[PIISpan]) -> List[PIISpan]:
        """Filter PERSON spans to reduce false positives.

        In PII datasets the target name (e.g. the essay author) is
        typically the *first* multi-word PERSON mention.  Other person
        names in the text (historical figures, characters, etc.) are
        not PII.

        Heuristic:
        1. Find the first multi-word PERSON span (by text position) —
           this is treated as the reference (PII) name.
        2. Build a set of that name's component words.
        3. Keep a PERSON span only if it is the reference full name,
           or its text matches one of the reference name's words.
        4. If no multi-word name is found, keep all PERSON spans as-is.
        """
        # Find the first multi-word PERSON name by position
        sorted_persons = sorted(
            (s for s in spans if s.entity_type == "PERSON"),
            key=lambda s: s.start,
        )
        reference_words: set[str] = set()
        for s in sorted_persons:
            clean = s.text.rstrip("'s").rstrip("\u2019s")
            words = clean.split()
            if len(words) >= 2:
                for w in words:
                    reference_words.add(w.lower())
                break

        if not reference_words:
            return spans

        result: List[PIISpan] = []
        for s in spans:
            if s.entity_type != "PERSON":
                result.append(s)
                continue
            clean = s.text.rstrip("'s").rstrip("\u2019s")
            words = clean.split()
            if len(words) >= 2:
                # Multi-word — keep only if ALL words match reference
                if all(w.lower() in reference_words for w in words):
                    result.append(s)
            else:
                # Single-word — keep if matches a reference word
                if words and words[0].lower() in reference_words:
                    result.append(s)

        return result

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect(self, text: str) -> List[PIISpan]:
        """Run all detectors and return de-duplicated spans."""
        all_spans: List[PIISpan] = []
        for detector in self.detectors:
            all_spans.extend(detector.detect(text))
        resolved = self._resolve_overlaps(all_spans)
        return self._filter_person_spans(resolved)

    def detect_batch(self, texts: List[str]) -> List[List[PIISpan]]:
        """Run detection on a list of texts."""
        return [self.detect(t) for t in texts]
