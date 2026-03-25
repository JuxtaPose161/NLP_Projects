"""Evaluation utilities for PII detection."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

from .pii_span import PIISpan


# ------------------------------------------------------------------
# IoU
# ------------------------------------------------------------------
def compute_iou(span1: PIISpan, span2: PIISpan) -> float:
    """Character-level Intersection-over-Union between two spans."""
    inter_start = max(span1.start, span2.start)
    inter_end = min(span1.end, span2.end)
    intersection = max(0, inter_end - inter_start)
    if intersection == 0:
        return 0.0
    union = (span1.end - span1.start) + (span2.end - span2.start) - intersection
    if union == 0:
        return 0.0
    return intersection / union


# ------------------------------------------------------------------
# Span matching
# ------------------------------------------------------------------
def match_spans(
    predicted: List[PIISpan],
    ground_truth: List[PIISpan],
    iou_threshold: float = 0.5,
    type_aware: bool = False,
) -> Tuple[List[Tuple[PIISpan, PIISpan]], List[PIISpan], List[PIISpan]]:
    """Greedy bipartite matching of predicted spans to ground-truth spans.

    Args:
        type_aware: if True, only match spans with the same entity_type.

    Returns:
        tp_pairs:  list of (predicted, ground_truth) matched pairs
        fp_spans:  unmatched predicted spans
        fn_spans:  unmatched ground-truth spans
    """
    # Build a list of (iou, pred_idx, gt_idx) candidates
    candidates: List[Tuple[float, int, int]] = []
    for pi, pred in enumerate(predicted):
        for gi, gt in enumerate(ground_truth):
            if type_aware and pred.entity_type != gt.entity_type:
                continue
            iou = compute_iou(pred, gt)
            if iou >= iou_threshold:
                candidates.append((iou, pi, gi))

    # Greedy: highest IoU first
    candidates.sort(key=lambda x: -x[0])

    matched_pred: set[int] = set()
    matched_gt: set[int] = set()
    tp_pairs: List[Tuple[PIISpan, PIISpan]] = []

    for iou_val, pi, gi in candidates:
        if pi not in matched_pred and gi not in matched_gt:
            tp_pairs.append((predicted[pi], ground_truth[gi]))
            matched_pred.add(pi)
            matched_gt.add(gi)

    fp_spans = [p for i, p in enumerate(predicted) if i not in matched_pred]
    fn_spans = [g for i, g in enumerate(ground_truth) if i not in matched_gt]

    return tp_pairs, fp_spans, fn_spans


# ------------------------------------------------------------------
# Detector evaluation
# ------------------------------------------------------------------
def _safe_div(a: int, b: int) -> float:
    return a / b if b else 0.0


def evaluate_detector(
    detector,
    texts: List[str],
    ground_truths: List[List[PIISpan]],
    iou_threshold: float = 0.5,
    type_aware: bool = False,
) -> Dict:
    """Run *detector* on each text and compute micro-averaged P / R / F1.

    Returns a dict with keys:
        precision, recall, f1          — micro-averaged floats
        total_tp, total_fp, total_fn   — aggregate counts
        per_type                       — dict[entity_type -> {precision, recall, f1}]
    """
    total_tp = 0
    total_fp = 0
    total_fn = 0

    per_type_tp: Dict[str, int] = defaultdict(int)
    per_type_fp: Dict[str, int] = defaultdict(int)
    per_type_fn: Dict[str, int] = defaultdict(int)

    for text, gt_spans in zip(texts, ground_truths):
        pred_spans = detector.detect(text)
        tp_pairs, fp_spans, fn_spans = match_spans(pred_spans, gt_spans, iou_threshold, type_aware)

        total_tp += len(tp_pairs)
        total_fp += len(fp_spans)
        total_fn += len(fn_spans)

        # Per-type counts from TP pairs (use ground-truth type)
        for _pred, gt in tp_pairs:
            per_type_tp[gt.entity_type] += 1

        for fp in fp_spans:
            per_type_fp[fp.entity_type] += 1

        for fn in fn_spans:
            per_type_fn[fn.entity_type] += 1

    precision = _safe_div(total_tp, total_tp + total_fp)
    recall = _safe_div(total_tp, total_tp + total_fn)
    f1 = _safe_div(2 * precision * recall, precision + recall) if (precision + recall) else 0.0

    # Per-type breakdown
    all_types = set(per_type_tp) | set(per_type_fp) | set(per_type_fn)
    per_type: Dict[str, Dict[str, float]] = {}
    for etype in sorted(all_types):
        tp_e = per_type_tp[etype]
        fp_e = per_type_fp[etype]
        fn_e = per_type_fn[etype]
        p = _safe_div(tp_e, tp_e + fp_e)
        r = _safe_div(tp_e, tp_e + fn_e)
        f = _safe_div(2 * p * r, p + r) if (p + r) else 0.0
        per_type[etype] = {"precision": p, "recall": r, "f1": f}

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "per_type": per_type,
    }
