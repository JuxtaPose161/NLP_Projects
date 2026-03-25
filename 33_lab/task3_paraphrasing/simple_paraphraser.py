"""SimpleSynonymParaphraser — synonym substitution via NLTK WordNet."""

from __future__ import annotations

import random
from typing import List

import nltk
from nltk.corpus import wordnet as wn


def _ensure_nltk_data() -> None:
    """Download required NLTK resources if they are not already present."""
    for resource in ("wordnet", "averaged_perceptron_tagger_eng", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{resource}" if resource != "averaged_perceptron_tagger_eng" else f"taggers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


# Map Penn Treebank POS tags to WordNet POS constants
_POS_MAP = {
    "NN": wn.NOUN, "NNS": wn.NOUN, "NNP": wn.NOUN, "NNPS": wn.NOUN,
    "VB": wn.VERB, "VBD": wn.VERB, "VBG": wn.VERB, "VBN": wn.VERB,
    "VBP": wn.VERB, "VBZ": wn.VERB,
    "JJ": wn.ADJ, "JJR": wn.ADJ, "JJS": wn.ADJ,
}


class SimpleSynonymParaphraser:
    """Generate paraphrases by randomly replacing words with WordNet synonyms."""

    def __init__(self) -> None:
        _ensure_nltk_data()

    # ------------------------------------------------------------------
    @staticmethod
    def _get_synonyms(word: str, pos: str | None) -> List[str]:
        """Return a deduplicated list of synonyms for *word* (excluding itself)."""
        synsets = wn.synsets(word, pos=pos) if pos else wn.synsets(word)
        synonyms: set[str] = set()
        for syn in synsets:
            for lemma in syn.lemmas():
                name = lemma.name().replace("_", " ")
                if name.lower() != word.lower():
                    synonyms.add(name)
        return list(synonyms)

    # ------------------------------------------------------------------
    def paraphrase(
        self,
        text: str,
        n_variants: int = 3,
        substitution_rate: float = 0.3,
    ) -> List[str]:
        """Return *n_variants* paraphrased versions of *text*.

        Parameters
        ----------
        text:
            Source sentence / paragraph.
        n_variants:
            How many variants to produce.
        substitution_rate:
            Fraction of eligible words to replace in each variant (0‒1).
        """
        tokens = nltk.word_tokenize(text)
        tagged = nltk.pos_tag(tokens)

        # Pre-compute synonym candidates for every token
        candidates: list[tuple[str, list[str]]] = []
        for word, tag in tagged:
            wn_pos = _POS_MAP.get(tag)
            if wn_pos is not None:
                syns = self._get_synonyms(word, wn_pos)
            else:
                syns = []
            candidates.append((word, syns))

        # Indices that have at least one synonym
        eligible_indices = [i for i, (_, syns) in enumerate(candidates) if syns]

        variants: List[str] = []
        for _ in range(n_variants):
            new_tokens = list(tokens)

            # Decide which eligible positions to substitute
            n_subs = max(1, int(len(eligible_indices) * substitution_rate))
            chosen = random.sample(eligible_indices, min(n_subs, len(eligible_indices)))

            for idx in chosen:
                word, syns = candidates[idx]
                replacement = random.choice(syns)
                # Preserve original capitalisation style
                if word[0].isupper():
                    replacement = replacement.capitalize()
                elif word.isupper():
                    replacement = replacement.upper()
                new_tokens[idx] = replacement

            variants.append(" ".join(new_tokens))

        return variants
