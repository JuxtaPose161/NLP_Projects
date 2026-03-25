"""MaskingEvaluator — measures PII leakage after masking."""

from __future__ import annotations

import re
from typing import Any, Dict, List

import pandas as pd

from task1_pii_detection.pii_span import PIISpan


class MaskingEvaluator:
    """Evaluate masking quality by checking whether original PII leaked."""

    # ------------------------------------------------------------------
    @staticmethod
    def _pii_leaked(pii_text: str, masked_text: str) -> bool:
        """Return True if *pii_text* is found in *masked_text*.

        Uses word-boundary anchors (``\\b``) on each side when the
        corresponding edge of *pii_text* is a word character, so that
        partial in-word matches are not counted as leakage.
        """
        escaped = re.escape(pii_text)
        left = r"\b" if re.match(r"\w", pii_text) else ""
        right = r"\b" if re.search(r"\w$", pii_text) else ""
        pattern = left + escaped + right
        return bool(re.search(pattern, masked_text))

    # ------------------------------------------------------------------
    def evaluate(
        self,
        original_text: str,
        masked_text: str,
        original_spans: List[PIISpan],
    ) -> Dict[str, Any]:
        """Check how many original PII values still appear in *masked_text*.

        Returns
        -------
        dict
            Keys: ``total_pii``, ``leaked_pii``, ``leakage_rate``,
            ``leaked_items``.
        """
        unique_texts = list({span.text for span in original_spans})
        leaked: List[str] = [
            t for t in unique_texts if self._pii_leaked(t, masked_text)
        ]
        total = len(unique_texts)
        return {
            "total_pii": total,
            "leaked_pii": len(leaked),
            "leakage_rate": len(leaked) / total if total else 0.0,
            "leaked_items": leaked,
        }

    # ------------------------------------------------------------------
    def compare_maskers(
        self,
        text: str,
        spans: List[PIISpan],
        maskers_dict: Dict[str, Any],
    ) -> pd.DataFrame:
        """Run every masker on *text* and return a comparison DataFrame.

        Parameters
        ----------
        text : str
            Original text.
        spans : list[PIISpan]
            Detected PII spans.
        maskers_dict : dict[str, masker]
            Mapping of masker name to masker instance.  Each masker must
            expose a ``.mask(text, spans)`` method.  If it returns a tuple
            (like ``FakerMasker``), only the first element (the masked
            string) is used.

        Returns
        -------
        pd.DataFrame
            One row per masker with columns ``masker``, ``total_pii``,
            ``leaked_pii``, ``leakage_rate``.
        """
        rows: List[Dict[str, Any]] = []
        for name, masker in maskers_dict.items():
            result = masker.mask(text, spans)
            masked_text = result[0] if isinstance(result, tuple) else result
            stats = self.evaluate(text, masked_text, spans)
            rows.append(
                {
                    "masker": name,
                    "total_pii": stats["total_pii"],
                    "leaked_pii": stats["leaked_pii"],
                    "leakage_rate": stats["leakage_rate"],
                }
            )
        return pd.DataFrame(rows)
