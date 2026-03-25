"""End-to-end PII anonymization pipeline: detect -> mask -> paraphrase."""

import sys
import os
import random

import pandas as pd

# ---------------------------------------------------------------------------
# Make sibling packages importable when 33_lab's *parent* is on sys.path
# (the typical case when running from a notebook that does
#  sys.path.insert(0, ".../33_lab") or similar).
# ---------------------------------------------------------------------------
_PARENT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from task1_pii_detection import CombinedPIIDetector, PIISpan
from task2_masking import PlaceholderMasker
# T5Paraphraser is imported lazily to avoid loading a ~400 MB model at
# import time.


class PIIAnonymizationPipeline:
    """Detect PII, mask it, then paraphrase the masked text."""

    def __init__(self, detector=None, masker=None, paraphraser=None):
        self.detector = detector if detector is not None else CombinedPIIDetector()
        self.masker = masker if masker is not None else PlaceholderMasker()
        self._paraphraser = paraphraser  # None => lazy-load T5 on first use

    # ------------------------------------------------------------------
    # Lazy T5 loader
    # ------------------------------------------------------------------
    @property
    def paraphraser(self):
        if self._paraphraser is None:
            from task3_paraphrasing import T5Paraphraser
            self._paraphraser = T5Paraphraser()
        return self._paraphraser

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------
    def process(self, text: str) -> dict:
        """Run the full detect -> mask -> paraphrase pipeline.

        Returns
        -------
        dict with keys:
            original              – the input text
            detected_spans        – list of PIISpan
            masked_text           – text after masking
            paraphrased_variants  – list of paraphrased strings
            metrics               – summary statistics
        """
        # 1. Detect
        spans = self.detector.detect(text)

        # 2. Mask
        masked_result = self.masker.mask(text, spans)
        # PlaceholderMasker.mask() returns str;
        # FakerMasker.mask() returns (str, dict).
        if isinstance(masked_result, tuple):
            masked_text, faker_map = masked_result
        else:
            masked_text = masked_result
            faker_map = {}

        # 3. Paraphrase
        paraphrased = self.paraphraser.paraphrase(masked_text)

        # 4. Metrics
        entity_counts = {}
        for span in spans:
            entity_counts[span.entity_type] = entity_counts.get(span.entity_type, 0) + 1

        metrics = {
            "total_pii_detected": len(spans),
            "entity_counts": entity_counts,
            "masked_length": len(masked_text),
            "original_length": len(text),
            "num_paraphrased_variants": len(paraphrased),
            "faker_map": faker_map,
        }

        return {
            "original": text,
            "detected_spans": spans,
            "masked_text": masked_text,
            "paraphrased_variants": paraphrased,
            "metrics": metrics,
        }

    # ------------------------------------------------------------------
    # Convenience: pick a random resume from the CSV dataset
    # ------------------------------------------------------------------
    def process_random_from_dataset(self, seed: int = 42) -> dict:
        """Load pii_dataset.csv, pick a random row, and run the pipeline.

        Parameters
        ----------
        seed : int
            Random seed for reproducible row selection.

        Returns
        -------
        dict – same as process(), with an extra 'row_index' key.
        """
        csv_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "data",
            "pii_dataset.csv",
        )
        df = pd.read_csv(csv_path)

        rng = random.Random(seed)
        row_index = rng.randint(0, len(df) - 1)
        text = str(df.iloc[row_index]["text"])

        result = self.process(text)
        result["row_index"] = row_index
        return result
