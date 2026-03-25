# Plan: Добавить ruT5-detox, ruGPT перефраз, расширить словарь грубых слов

## Context
Предыдущие 3 улучшения (классификаторы, лемматизация, T5 пост-обработка) уже реализованы и работают. Пользователь просит 3 новых улучшения:
1. Второй способ детоксификации через модель `s-nlp/ruT5-base-detox` (fine-tuned специально на detoxification)
2. Четвёртый способ перефразирования через `ai-forever/rugpt3medium_based_on_gpt2` (generative)
3. Расширить словарь грубыми/оскорбительными словами из комментариев (урод, мразь, гнида и т.д.)

---

## Изменение 1: Расширенный словарь грубых слов

**Файл:** `14_lab/data/dictionary.py`

Добавить множество `extra_rude_words` — грубые/оскорбительные слова, которые не мат, но часто используются в токсичных комментариях. HuggingFace-датасет содержит только обсценную лексику (~399 слов), но не оскорбления типа «урод», «мразь», «гнида», «дебил», «идиот» и т.п.

```python
# Дополнительные грубые/оскорбительные слова (не обсценные, но токсичные)
_EXTRA_RUDE_WORDS = {
    "урод", "уродка", "уродина",
    "мразь", "мразота", "мразотина",
    "гнида",
    "дебил", "дебилка", "дебилоид",
    "идиот", "идиотка", "идиотина",
    "кретин", "кретинка",
    "тупица", "тупой", "тупая", "тупорылый",
    "быдло",
    "чмо", "чмошник", "чмошница",
    "лох", "лохушка",
    "отброс", "отребье",
    "ублюдок", "ублюдочный",
    "подонок",
    "сволочь",
    "скотина", "скот",
    "мерзавец", "мерзавка",
    "негодяй", "негодяйка",
    "тварь",
    "дерьмо",
    "говно", "говнюк", "говнюшка",
    "засранец", "засранка",
    "придурок", "придурочный",
    "даун", "даунито",
    "шлюха", "шалава",
    "уебан", "уебок",
    "долбоёб", "долбоеб",
    "мудак", "мудачка", "мудачьё",
    "козёл", "козлина",
    "баран", "овца",
    "свинья", "свиноматка",
    "выродок",
    "ничтожество",
    "дрянь",
    "падаль", "падла",
    "отморозок",
    "психопат",
    "недоумок",
    "олух",
    "болван",
}

swear_words_set = set(swear_words_df["word"].str.strip().str.lower()) | _EXTRA_RUDE_WORDS
```

Лемматизация через `SwearLemmaDetector` автоматически покроет все словоформы этих слов (урода, уроду, уродом, уроды и т.д.).

---

## Изменение 2: ruT5-base-detox — специализированный детоксификатор

**Новый файл:** `14_lab/task2_paraphrasing/t5_detox.py`

Модель `s-nlp/ruT5-base-detox` — T5, fine-tuned специально на задачу перевода токсичного текста в нейтральный. В отличие от `cointegrated/rut5-base-paraphraser`, она обучена именно на параллельном корпусе toxic→neutral.

```python
"""Детоксификация текста через s-nlp/ruT5-base-detox."""

import re
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .lemmatizer import SwearLemmaDetector

_MODEL_NAME = "s-nlp/ruT5-base-detox"
_CACHE_DIR = Path("./models_cache")


class RussianT5Detoxifier:
    """Перевод токсичного текста в нейтральный через ruT5-base-detox."""

    def __init__(self, model_name=_MODEL_NAME, cache_dir=_CACHE_DIR,
                 swear_detector: SwearLemmaDetector | None = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(cache_dir))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, cache_dir=str(cache_dir))
        self.model.to(self.device).eval()
        self.swear_detector = swear_detector

    def _clean_swears(self, text: str) -> str:
        # Аналогично RussianT5Paraphraser._clean_swears
        ...

    def detoxify(self, text: str, n_variants: int = 3, max_length: int = 256,
                 beams: int = 5) -> list[str]:
        """Генерация нейтральных версий токсичного текста."""
        inputs = self.tokenizer(text, return_tensors="pt", max_length=max_length,
                                truncation=True).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_length=max_length,
                num_beams=beams, num_return_sequences=n_variants,
                repetition_penalty=1.5,
            )
        results = []
        for output in outputs:
            decoded = self.tokenizer.decode(output, skip_special_tokens=True)
            if decoded and decoded != text:
                decoded = self._clean_swears(decoded)
                results.append(decoded)
        # Дедупликация + дополнение
        seen = set()
        unique = [r for r in results if not (r in seen or seen.add(r))]
        while len(unique) < n_variants:
            unique.append(unique[-1] if unique else text)
        return unique[:n_variants]

    def detoxify_batch(self, texts: list[str], **kwargs) -> list[list[str]]:
        return [self.detoxify(t, **kwargs) for t in texts]
```

**Отличие от T5Paraphraser:** не используем `do_sample=True` / `temperature` — detox модель обучена на deterministic перевод, beam search достаточно. Основной метод — `detoxify()`, а не `paraphrase()`.

---

## Изменение 3: ruGPT — генеративный перефраз через промпт

**Новый файл:** `14_lab/task2_paraphrasing/rugpt_paraphraser.py`

Используем `ai-forever/rugpt3medium_based_on_gpt2` — русский GPT-2 (medium, ~355M параметров). Перефраз через промпт: подаём текст с инструкцией "Перефразируй нейтрально:", модель генерирует продолжение.

```python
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

    def __init__(self, model_name=_MODEL_NAME, cache_dir=_CACHE_DIR,
                 swear_detector: SwearLemmaDetector | None = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(cache_dir))
        self.model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=str(cache_dir))
        self.model.to(self.device).eval()
        self.swear_detector = swear_detector
        # pad_token не установлен у GPT-2 моделей
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _clean_swears(self, text): ...

    def paraphrase(self, text: str, n_variants: int = 3, max_new_tokens: int = 128,
                   temperature: float = 0.9, top_p: float = 0.95) -> list[str]:
        prompt = f"Перефразируй нейтрально: {text}\nНейтральный вариант:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        results = []
        with torch.no_grad():
            for _ in range(n_variants):
                output = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens,
                    do_sample=True, temperature=temperature,
                    top_p=top_p, repetition_penalty=1.3,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
                generated = self.tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True)
                # Берём первое предложение (до точки/переноса)
                generated = generated.split("\n")[0].strip()
                if generated:
                    generated = self._clean_swears(generated)
                    results.append(generated)
        # Дедупликация + дополнение
        ...
        return unique[:n_variants]
```

**Ключевые моменты:**
- GPT-2 = causal LM, нужен `AutoModelForCausalLM`
- Генерируем по одному (n_variants раз) с `do_sample=True` для разнообразия
- Обрезаем промпт из выхода, берём только первое предложение
- `pad_token = eos_token` — стандартный workaround для GPT-2

---

## Изменение 4: Обновить `__init__.py`

**Файл:** `14_lab/task2_paraphrasing/__init__.py`

Lazy-загрузка для обоих новых модулей (аналогично `RussianT5Paraphraser`):

```python
def __getattr__(name):
    if name == "RussianT5Paraphraser":
        from .t5_paraphraser import RussianT5Paraphraser
        return RussianT5Paraphraser
    if name == "RussianT5Detoxifier":
        from .t5_detox import RussianT5Detoxifier
        return RussianT5Detoxifier
    if name == "RuGPTParaphraser":
        from .rugpt_paraphraser import RuGPTParaphraser
        return RuGPTParaphraser
    raise AttributeError(...)

__all__ = ["DictionaryReplacer", "RussianT5Paraphraser", "RussianT5Detoxifier",
           "RuGPTParaphraser", "ParaphraseEvaluator", "SwearLemmaDetector"]
```

---

## Изменение 5: Обновить notebook

**Файл:** `14_lab/lab14.ipynb`

### Задание 2 — расширить секцию перефразирования:

1. **Cell 29** — обновить: показать размер расширенного словаря
2. **Новые ячейки после cell 31** — добавить:
   - **3.3 Детоксификация через ruT5-detox** — загрузка `RussianT5Detoxifier`, генерация на тех же 5 текстах
   - **3.4 Перефразирование через ruGPT** — загрузка `RuGPTParaphraser`, генерация на тех же 5 текстах
3. **Обновить оценку (cell 33)** — добавить eval для detox и ruGPT методов
4. **Обновить графики (cell 34)** — 4 метода вместо 2 на bar chart и scatter
5. **Обновить выводы (cell 37)** — упомянуть 4 метода перефразирования и расширенный словарь

---

## Файлы для изменения

| Файл | Изменение |
|------|-----------|
| `data/dictionary.py` | Добавить `_EXTRA_RUDE_WORDS`, объединить с HF словарём |
| `task2_paraphrasing/t5_detox.py` | **НОВЫЙ** — `RussianT5Detoxifier` |
| `task2_paraphrasing/rugpt_paraphraser.py` | **НОВЫЙ** — `RuGPTParaphraser` |
| `task2_paraphrasing/__init__.py` | Lazy-экспорт новых классов |
| `lab14.ipynb` | Новые ячейки для detox/ruGPT, обновить eval/графики/выводы |

---

## Порядок реализации

1. Расширить словарь в `data/dictionary.py`
2. Создать `t5_detox.py` с `RussianT5Detoxifier`
3. Создать `rugpt_paraphraser.py` с `RuGPTParaphraser`
4. Обновить `task2_paraphrasing/__init__.py`
5. Обновить notebook — новые ячейки, eval, графики, выводы

---

## Проверка

1. Словарь: `from data import swear_words_set; print(len(swear_words_set))` — должно быть > 399
2. Лемматизация расширенного словаря: `SwearLemmaDetector(swear_words_set).is_swear("урода")` → True
3. ruT5-detox: `RussianT5Detoxifier().detoxify("токсичный текст")` — возвращает нейтральные варианты
4. ruGPT: `RuGPTParaphraser().paraphrase("токсичный текст")` — возвращает перефразировки
5. Notebook: все 4 метода в сравнении, графики обновлены
