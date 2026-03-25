"""Данные для лабораторной работы №14: Фильтрация неподходящего контента."""

from .data import train_df, test_df
from .dictionary import swear_words_df, swear_words_set

__all__ = ["train_df", "test_df", "swear_words_df", "swear_words_set"]
