from dataclasses import dataclass


@dataclass
class PIISpan:
    start: int
    end: int
    entity_type: str
    text: str
    score: float = 1.0
