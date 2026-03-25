"""
Sample texts and ground-truth PII spans extracted from pii_dataset.csv.

Exports:
    SAMPLE_TEXTS   -- list[str], the raw text of each selected row
    GROUND_TRUTH   -- list[list[PIISpan]], ground-truth spans per text
    SAMPLE_INDICES -- list[int], row indices used
"""

import ast
import os
import pathlib

import pandas as pd

# ---------------------------------------------------------------------------
# Resolve path to the CSV (works regardless of cwd)
# ---------------------------------------------------------------------------
_DATA_DIR = pathlib.Path(__file__).resolve().parent
_CSV_PATH = _DATA_DIR / "pii_dataset.csv"

# ---------------------------------------------------------------------------
# Fixed sample indices (capped at max row 4433)
# ---------------------------------------------------------------------------
SAMPLE_INDICES = [0, 5, 10, 29, 44, 50, 100, 200, 500, 719, 725, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4400]

# ---------------------------------------------------------------------------
# BIO entity-type mapping
# ---------------------------------------------------------------------------
_ENTITY_MAP = {
    "NAME_STUDENT": "PERSON",
    "PHONE_NUM": "PHONE",
    "EMAIL": "EMAIL",
    "STREET_ADDRESS": "ADDRESS",
    "USERNAME": "USERNAME",
    "URL_PERSONAL": "URL",
}

# Allow import even when the CSV is absent (e.g. during linting)
# fmt: off
try:
    _df = pd.read_csv(_CSV_PATH)
except FileNotFoundError:
    _df = None
# fmt: on


def _strip_trailing_punct(text: str) -> str:
    """Remove trailing commas, periods, semicolons, colons from span text."""
    return text.rstrip(".,;:")


def _extract_spans(tokens, whitespace_flags, labels):
    """Walk tokens and BIO labels to produce a list of PIISpan objects.

    Steps:
        1. Compute character offsets by accumulating token lengths + whitespace.
        2. Group consecutive B-/I- tags into spans.
        3. Map entity types via _ENTITY_MAP.
        4. Strip trailing punctuation from span text and adjust end offset.
    """
    # Lazy import to avoid circular dependency
    from task1_pii_detection.pii_span import PIISpan

    # -- character offsets per token --
    offsets = []  # (start, end) for each token
    pos = 0
    for i, tok in enumerate(tokens):
        start = pos
        end = start + len(tok)
        offsets.append((start, end))
        pos = end
        if whitespace_flags[i]:
            pos += 1  # single space

    # -- group BIO tags into spans --
    spans = []
    current_type = None
    span_start_idx = None

    for i, label in enumerate(labels):
        if label.startswith("B-"):
            # Flush previous span
            if current_type is not None:
                spans.append((span_start_idx, i - 1, current_type))
            bio_type = label[2:]
            current_type = bio_type
            span_start_idx = i
        elif label.startswith("I-"):
            bio_type = label[2:]
            if current_type != bio_type:
                # Mismatched I- tag: flush previous, start new
                if current_type is not None:
                    spans.append((span_start_idx, i - 1, current_type))
                current_type = bio_type
                span_start_idx = i
        else:
            # O tag
            if current_type is not None:
                spans.append((span_start_idx, i - 1, current_type))
                current_type = None
                span_start_idx = None

    # Flush last span
    if current_type is not None:
        spans.append((span_start_idx, len(labels) - 1, current_type))

    # -- build PIISpan objects --
    pii_spans = []
    for tok_start, tok_end, bio_type in spans:
        char_start = offsets[tok_start][0]
        char_end = offsets[tok_end][1]

        # Reconstruct span text with whitespace between tokens
        parts = []
        for j in range(tok_start, tok_end + 1):
            parts.append(tokens[j])
            if j < tok_end and whitespace_flags[j]:
                parts.append(" ")
        raw_text = "".join(parts)

        # Strip trailing punctuation
        clean_text = _strip_trailing_punct(raw_text)
        char_end -= len(raw_text) - len(clean_text)

        mapped_type = _ENTITY_MAP.get(bio_type, bio_type)
        pii_spans.append(PIISpan(
            start=char_start,
            end=char_end,
            entity_type=mapped_type,
            text=clean_text,
            score=1.0,
        ))

    return pii_spans


def _load():
    """Load sample texts and ground truth from the CSV."""
    if _df is None:
        return [], []

    texts = []
    ground_truth = []
    max_idx = len(_df) - 1

    for idx in SAMPLE_INDICES:
        if idx > max_idx:
            continue
        row = _df.iloc[idx]
        texts.append(row["text"])

        tokens = ast.literal_eval(row["tokens"])
        ws = ast.literal_eval(row["trailing_whitespace"])
        labels = ast.literal_eval(row["labels"])

        spans = _extract_spans(tokens, ws, labels)
        ground_truth.append(spans)

    return texts, ground_truth


SAMPLE_TEXTS, GROUND_TRUTH = _load()
