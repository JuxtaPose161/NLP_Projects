"""Загрузка датасета Toxic Russian Comments с HuggingFace."""

from datasets import load_dataset

_dataset = load_dataset("AlexSham/Toxic_Russian_Comments")

train_df = _dataset["train"].to_pandas()
test_df = _dataset["test"].to_pandas()
