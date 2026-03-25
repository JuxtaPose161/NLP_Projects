from .pii_span import PIISpan
from .regex_detector import RegexPIIDetector
from .ner_detector import NERPIIDetector
from .presidio_detector import PresidioPIIDetector
from .combined_detector import CombinedPIIDetector
from .evaluator import compute_iou, match_spans, evaluate_detector


def __getattr__(name):
    if name == "TransformersNERDetector":
        from .transformers_detector import TransformersNERDetector
        return TransformersNERDetector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "PIISpan",
    "RegexPIIDetector",
    "NERPIIDetector",
    "PresidioPIIDetector",
    "TransformersNERDetector",
    "CombinedPIIDetector",
    "compute_iou",
    "match_spans",
    "evaluate_detector",
]
