"""T5Paraphraser — paraphrase generation with Vamsi/T5_Paraphrase_Paws."""

from __future__ import annotations

from pathlib import Path
from typing import List

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

_MODEL_NAME = "Vamsi/T5_Paraphrase_Paws"
_CACHE_DIR = Path("./models_cache")


class T5Paraphraser:
    """Generate paraphrases using a fine-tuned T5 model."""

    def __init__(self, cache_dir: str | Path = _CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(
            _MODEL_NAME, cache_dir=str(self.cache_dir)
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            _MODEL_NAME, cache_dir=str(self.cache_dir)
        ).to(self.device)
        self.model.eval()

    # ------------------------------------------------------------------
    def paraphrase(
        self,
        text: str,
        n_variants: int = 3,
        strategy: str = "sampling",
        max_length: int = 256,
    ) -> List[str]:
        """Return *n_variants* paraphrased versions of *text*.

        Parameters
        ----------
        text:
            Source sentence / paragraph.
        n_variants:
            Number of paraphrase variants to return.
        strategy:
            Generation strategy — ``'beam'``, ``'sampling'``, or ``'diverse'``.
        max_length:
            Maximum number of tokens in the generated output.
        """
        import nltk
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab", quiet=True)

        sentences = nltk.sent_tokenize(text)
        all_sentence_variants = []

        for sentence in sentences:
            input_text = f"paraphrase: {sentence} </s>"
            encoding = self.tokenizer(
                input_text,
                return_tensors="pt",
                max_length=max_length,
                padding="max_length",
                truncation=True,
            ).to(self.device)

            gen_kwargs = self._build_gen_kwargs(n_variants, strategy, max_length)

            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=encoding["input_ids"],
                    attention_mask=encoding["attention_mask"],
                    trust_remote_code=True,
                    **gen_kwargs,
                )

            paraphrases: List[str] = []
            for output in outputs:
                decoded = self.tokenizer.decode(output, skip_special_tokens=True)
                if decoded not in paraphrases:
                    paraphrases.append(decoded)

            # Ensure we return exactly n_variants (pad with last if needed)
            while len(paraphrases) < n_variants:
                paraphrases.append(paraphrases[-1] if paraphrases else sentence)
            
            all_sentence_variants.append(paraphrases[:n_variants])

        final_variants = []
        for i in range(n_variants):
            combined = " ".join([sent_vars[i] for sent_vars in all_sentence_variants])
            final_variants.append(combined)

        return final_variants

    # ------------------------------------------------------------------
    @staticmethod
    def _build_gen_kwargs(n_variants: int, strategy: str, max_length: int) -> dict:
        """Translate *strategy* into ``model.generate`` keyword arguments."""
        base = {"max_length": max_length, "num_return_sequences": n_variants}

        if strategy == "beam":
            # Beam-search multinomial sampling: combines beam quality
            # with stochastic diversity
            return {
                **base,
                "num_beams": max(n_variants * 4, 10),
                "do_sample": True,
                "top_k": 100,
                "temperature": 1.3,
                "no_repeat_ngram_size": 3,
                "repetition_penalty": 2.5,
            }

        if strategy == "sampling":
            return {
                **base,
                "do_sample": True,
                "top_k": 80,
                "top_p": 0.95,
                "temperature": 1.3,
                "no_repeat_ngram_size": 3,
                "repetition_penalty": 2.5,
            }

        if strategy == "diverse":
            # Diverse beam search with high penalty to push groups apart
            groups = max(n_variants, 3)
            return {
                **base,
                "num_beams": groups * 6,
                "num_beam_groups": groups,
                "diversity_penalty": 20.0,
                "no_repeat_ngram_size": 2,
                "repetition_penalty": 3.5,
                "early_stopping": True,
            }

        raise ValueError(
            f"Unknown strategy '{strategy}'. Choose from 'beam', 'sampling', 'diverse'."
        )
