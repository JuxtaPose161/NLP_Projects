"""BackTranslationParaphraser — EN -> RU -> EN round-trip paraphrasing."""

from __future__ import annotations

from pathlib import Path
from typing import List

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

_EN_RU_MODEL = "Helsinki-NLP/opus-mt-en-ru"
_RU_EN_MODEL = "Helsinki-NLP/opus-mt-ru-en"
_CACHE_DIR = Path("./models_cache")


class BackTranslationParaphraser:
    """Generate paraphrases by translating EN -> RU -> EN with varying temperature."""

    def __init__(self, cache_dir: str | Path = _CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # EN -> RU
        self.en_ru_tokenizer = AutoTokenizer.from_pretrained(
            _EN_RU_MODEL, cache_dir=str(self.cache_dir)
        )
        self.en_ru_model = AutoModelForSeq2SeqLM.from_pretrained(
            _EN_RU_MODEL, cache_dir=str(self.cache_dir)
        ).to(self.device)
        self.en_ru_model.eval()

        # RU -> EN
        self.ru_en_tokenizer = AutoTokenizer.from_pretrained(
            _RU_EN_MODEL, cache_dir=str(self.cache_dir)
        )
        self.ru_en_model = AutoModelForSeq2SeqLM.from_pretrained(
            _RU_EN_MODEL, cache_dir=str(self.cache_dir)
        ).to(self.device)
        self.ru_en_model.eval()

    # ------------------------------------------------------------------
    def _translate(
        self,
        text: str,
        tokenizer: AutoTokenizer,
        model: AutoModelForSeq2SeqLM,
        *,
        do_sample: bool = False,
        temperature: float = 1.0,
        max_length: int = 512,
    ) -> str:
        """Translate a single text string."""
        inputs = tokenizer(
            text, return_tensors="pt", max_length=max_length, truncation=True
        ).to(self.device)

        gen_kwargs: dict = {"max_length": max_length}
        if do_sample:
            gen_kwargs.update(
                do_sample=True,
                temperature=temperature,
                top_k=50,
                top_p=0.95,
            )

        with torch.no_grad():
            output = model.generate(**inputs, **gen_kwargs)

        return tokenizer.decode(output[0], skip_special_tokens=True)

    # ------------------------------------------------------------------
    def paraphrase(self, text: str, n_variants: int = 3) -> List[str]:
        """Return *n_variants* back-translated paraphrases of *text*.

        Different variants are produced by varying the sampling temperature
        during both the forward (EN->RU) and backward (RU->EN) passes.
        """
        import nltk
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab", quiet=True)

        sentences = nltk.sent_tokenize(text)
        all_sentence_variants = []

        # Temperature schedule: first variant uses greedy, rest use increasing temps
        temperatures = [0.0]  # 0.0 signals greedy (do_sample=False)
        if n_variants > 1:
            step = 0.6 / max(n_variants - 1, 1)
            temperatures += [0.7 + i * step for i in range(n_variants - 1)]

        for sentence in sentences:
            variants: List[str] = []
            seen: set[str] = set()

            for temp in temperatures[: n_variants]:
                use_sampling = temp > 0.0

                # EN -> RU
                ru_text = self._translate(
                    sentence,
                    self.en_ru_tokenizer,
                    self.en_ru_model,
                    do_sample=use_sampling,
                    temperature=temp if use_sampling else 1.0,
                )

                # RU -> EN
                en_text = self._translate(
                    ru_text,
                    self.ru_en_tokenizer,
                    self.ru_en_model,
                    do_sample=use_sampling,
                    temperature=temp if use_sampling else 1.0,
                )

                if en_text not in seen:
                    seen.add(en_text)
                    variants.append(en_text)

            # Pad if we got fewer unique variants than requested
            while len(variants) < n_variants:
                ru_text = self._translate(
                    sentence,
                    self.en_ru_tokenizer,
                    self.en_ru_model,
                    do_sample=True,
                    temperature=1.2,
                )
                en_text = self._translate(
                    ru_text,
                    self.ru_en_tokenizer,
                    self.ru_en_model,
                    do_sample=True,
                    temperature=1.2,
                )
                if en_text not in seen:
                    seen.add(en_text)
                    variants.append(en_text)
                else:
                    # Avoid infinite loop — accept duplicate as last resort
                    variants.append(en_text)

            all_sentence_variants.append(variants[:n_variants])

        final_variants = []
        for i in range(n_variants):
            combined = " ".join([sent_vars[i] for sent_vars in all_sentence_variants])
            final_variants.append(combined)

        return final_variants
