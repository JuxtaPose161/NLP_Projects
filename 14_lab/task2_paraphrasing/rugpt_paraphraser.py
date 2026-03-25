"""Перефразирование через ruGPT3 (промпт-метод)."""

import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .lemmatizer import SwearLemmaDetector

_MODEL_NAME = "ai-forever/rugpt3medium_based_on_gpt2"
_CACHE_DIR = Path("./models_cache")


class RuGPTParaphraser:
    """Генеративный перефраз через ruGPT3 с промптом."""

    def __init__(self, model_name: str = _MODEL_NAME, cache_dir: Path = _CACHE_DIR,
                 swear_detector: SwearLemmaDetector | None = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=str(cache_dir)
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, cache_dir=str(cache_dir)
        )
        self.model.to(self.device).eval()
        self.swear_detector = swear_detector
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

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
        max_new_tokens: int = 128,
        temperature: float = 0.9,
        top_p: float = 0.95,
    ) -> list[str]:
        """Генерация n_variants перефразировок текста через промпт."""
        prompt = f"Перефразируй нейтрально: {text}\nНейтральный вариант:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        results = []
        with torch.no_grad():
            for _ in range(n_variants):
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=1.3,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
                generated = self.tokenizer.decode(
                    output[0][prompt_len:], skip_special_tokens=True
                )
                # Берём первое предложение (до переноса строки)
                generated = generated.split("\n")[0].strip()
                if generated:
                    generated = self._clean_swears(generated)
                    results.append(generated)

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
