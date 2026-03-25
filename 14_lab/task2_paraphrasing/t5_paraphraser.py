"""Перефразирование токсичных текстов с помощью ruT5."""

import re
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .lemmatizer import SwearLemmaDetector

_MODEL_NAME = "cointegrated/rut5-base-paraphraser"
_CACHE_DIR = Path("./models_cache")


class RussianT5Paraphraser:
    """Генерация нейтральных перефразировок русского текста."""

    def __init__(self, model_name: str = _MODEL_NAME, cache_dir: Path = _CACHE_DIR,
                 swear_detector: SwearLemmaDetector | None = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=str(cache_dir)
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, cache_dir=str(cache_dir)
        )
        self.model.to(self.device).eval()
        self.swear_detector = swear_detector

    def _clean_swears(self, text: str) -> str:
        """Заменить оставшиеся грубые слова на *** после генерации."""
        if self.swear_detector is None:
            return text
        tokens = text.split()
        result = []
        for token in tokens:
            clean = re.sub(r"[^\w]", "", token.lower())
            if clean and self.swear_detector.is_swear(clean):
                result.append("***")
            else:
                result.append(token)
        return " ".join(result)

    def paraphrase(
        self,
        text: str,
        n_variants: int = 3,
        max_length: int = 256,
        beams: int = 5,
        temperature: float = 1.0,
    ) -> list[str]:
        """Генерация n_variants перефразировок текста."""
        inputs = self.tokenizer(
            text, return_tensors="pt", max_length=max_length, truncation=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=beams,
                num_return_sequences=n_variants,
                do_sample=True,
                temperature=temperature,
                repetition_penalty=1.5,
            )

        results = []
        for output in outputs:
            decoded = self.tokenizer.decode(output, skip_special_tokens=True)
            if decoded and decoded != text:
                decoded = self._clean_swears(decoded)
                results.append(decoded)

        # Дедупликация с сохранением порядка
        seen = set()
        unique = []
        for r in results:
            if r not in seen:
                seen.add(r)
                unique.append(r)

        # Дополнить до n_variants при необходимости
        while len(unique) < n_variants:
            unique.append(unique[-1] if unique else text)

        return unique[:n_variants]

    def paraphrase_batch(
        self, texts: list[str], n_variants: int = 3, **kwargs
    ) -> list[list[str]]:
        return [self.paraphrase(t, n_variants=n_variants, **kwargs) for t in texts]
