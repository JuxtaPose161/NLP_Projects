"""FakerMasker — replaces PII spans with realistic fake data via Faker."""

from __future__ import annotations

from typing import Dict, List, Tuple

from faker import Faker

from task1_pii_detection.pii_span import PIISpan


class FakerMasker:
    """Replace each PII span with a contextually appropriate fake value.

    Parameters
    ----------
    seed : int | None
        Optional seed for reproducible fake data generation.
    """

    _GENERATORS = {
        "PERSON": "name",
        "EMAIL": "email",
        "EMAIL_ADDRESS": "email",
        "PHONE": "phone_number",
        "PHONE_NUMBER": "phone_number",
        "ADDRESS": "street_address",
        "URL": "url",
        "USERNAME": "user_name",
        "USER_NAME": "user_name",
    }

    def __init__(self, seed: int | None = None) -> None:
        self.fake = Faker("en_US")
        if seed is not None:
            Faker.seed(seed)

    # ------------------------------------------------------------------
    def _generate_fake(self, entity_type: str) -> str:
        generator_name = self._GENERATORS.get(entity_type.upper())
        if generator_name is not None:
            return getattr(self.fake, generator_name)()
        # Fallback: use a generic company name for ORG-like types,
        # otherwise return a placeholder with the type name.
        if "ORG" in entity_type.upper():
            return self.fake.company()
        if "DATE" in entity_type.upper():
            return self.fake.date()
        if "LOCATION" in entity_type.upper() or "GPE" in entity_type.upper():
            return self.fake.city()
        return f"[FAKE_{entity_type}]"

    # ------------------------------------------------------------------
    def mask(
        self, text: str, spans: List[PIISpan]
    ) -> Tuple[str, Dict[str, str]]:
        """Replace PII spans with fake data.

        Returns
        -------
        tuple[str, dict[str, str]]
            ``(masked_text, mapping)`` where *mapping* maps each original
            PII text to its fake replacement.
        """
        sorted_spans = sorted(spans, key=lambda s: s.start, reverse=True)
        mapping: Dict[str, str] = {}
        result = text

        for span in sorted_spans:
            # Reuse the same fake value for identical original text.
            if span.text not in mapping:
                mapping[span.text] = self._generate_fake(span.entity_type)
            fake_value = mapping[span.text]
            result = result[:span.start] + fake_value + result[span.end:]

        return result, mapping
