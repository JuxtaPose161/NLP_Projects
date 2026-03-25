"""Regex-based PII detector for EMAIL, PHONE, URL, and ADDRESS entities."""

from __future__ import annotations

import re
from typing import List

from .pii_span import PIISpan


class RegexPIIDetector:
    """Detects PII using regular expressions.

    Covers EMAIL, PHONE, URL, and ADDRESS patterns.
    Does NOT attempt to detect PERSON names (too noisy with regex).
    """

    PATTERNS: dict[str, re.Pattern] = {
        "EMAIL": re.compile(
            r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
        ),
        "PHONE": re.compile(
            r"(?:"
            r"\+?\d{1,3}[\s\-.]?"              # optional country code
            r")?"
            r"(?:\(\d{1,4}\)[\s\-.]?"          # area code in parens
            r"|\d{1,4}[\s\-.])"                # or area code without parens
            r"\d{3,5}"
            r"[\s\-.]?"
            r"\d{3,5}"
        ),
        "URL": re.compile(
            r"(?:https?://)?(?:www\.)?(?:[A-Za-z0-9.\-_']+\.)+(?:com|org|net|edu|io|me|co|uk|ru|biz|info|gov)(?:\.[A-Za-z0-9]{2,4})?(?:/[^\s,;\"'<>()]*)?",
            re.IGNORECASE
        ),
        "USERNAME": re.compile(
            r"(?<![A-Za-z0-9._%+\-])@[A-Za-z][A-Za-z0-9_.]{1,29}(?!\.[A-Za-z]{2,})"
        ),
        "ADDRESS": re.compile(
            r"\d{1,6}\s+"
            r"(?:[A-Z][a-zA-Z]+\s+){1,4}"
            r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|"
            r"Drive|Dr|Lane|Ln|Way|Court|Ct|Place|Pl|"
            r"Circle|Cir|Trail|Trl|Parkway|Pkwy|Highway|Hwy|"
            r"Terrace|Ter|Loop|Path|Pike|Square|Sq|"
            r"Forest|Skyway|Extensions|Pine|Creek|Ridge|"
            r"Pass|Run|Crossing|View|Point|Park|Glen|Meadow)"
            r"\.?"
            r"(?:\s*,?\s*(?:Suite|Ste|Apt|Unit|Apartment|#)\s*\d+)?",
            re.IGNORECASE,
        ),
    }

    def detect(self, text: str) -> List[PIISpan]:
        """Detect PII spans in *text* using regex patterns."""
        spans: List[PIISpan] = []
        for entity_type, pattern in self.PATTERNS.items():
            for match in pattern.finditer(text):
                spans.append(
                    PIISpan(
                        start=match.start(),
                        end=match.end(),
                        entity_type=entity_type,
                        text=match.group(),
                        score=1.0,
                    )
                )
        spans.sort(key=lambda s: s.start)
        return spans

    def detect_batch(self, texts: List[str]) -> List[List[PIISpan]]:
        """Run detection on a list of texts."""
        return [self.detect(t) for t in texts]
