"""ParaphraseEvaluator — BLEU, ROUGE-L, and BERTScore metrics."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
import nltk
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer as rs
from bert_score import score as bert_score_fn


class ParaphraseEvaluator:
    """Evaluate paraphrase quality using BLEU, ROUGE-L, and BERTScore."""

    def __init__(self) -> None:
        # Ensure punkt tokeniser is available for BLEU
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab", quiet=True)

        self._rouge = rs.RougeScorer(["rougeL"], use_stemmer=True)
        self._smoothing = SmoothingFunction().method1

    # ------------------------------------------------------------------
    def evaluate(self, original: str, paraphrased: str) -> Dict[str, float]:
        """Compute metrics between *original* and a single *paraphrased* text.

        Returns
        -------
        dict with keys ``'bleu'``, ``'rouge_l'``, ``'bert_score'``.
        """
        # BLEU
        ref_tokens = nltk.word_tokenize(original.lower())
        hyp_tokens = nltk.word_tokenize(paraphrased.lower())
        bleu = sentence_bleu(
            [ref_tokens], hyp_tokens, smoothing_function=self._smoothing
        )

        # ROUGE-L
        rouge_result = self._rouge.score(original, paraphrased)
        rouge_l = rouge_result["rougeL"].fmeasure

        # BERTScore
        _p, _r, f1 = bert_score_fn(
            [paraphrased],
            [original],
            lang="en",
            model_type="distilbert-base-uncased",
            verbose=False,
        )
        bert_s = f1[0].item()

        return {"bleu": bleu, "rouge_l": rouge_l, "bert_score": bert_s}

    # ------------------------------------------------------------------
    def evaluate_batch(
        self, original: str, paraphrased_list: List[str]
    ) -> pd.DataFrame:
        """Evaluate every variant in *paraphrased_list* against *original*.

        Returns
        -------
        DataFrame with columns ``['variant', 'bleu', 'rouge_l', 'bert_score']``.
        """
        rows: list[dict] = []
        for idx, para in enumerate(paraphrased_list, start=1):
            metrics = self.evaluate(original, para)
            rows.append({"variant": idx, **metrics})

        return pd.DataFrame(rows)
