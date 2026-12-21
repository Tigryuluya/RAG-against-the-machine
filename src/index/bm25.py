import re
from typing import List
import Stemmer

WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


_STEMMER = Stemmer.Stemmer("english")
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "to", "of", "in", "on",
    "for", "and", "or", "how", "what", "which", "do", "does", "can", "i",
    "it", "this", "that", "with", "be", "by", "as", "at", "from",
}

def tokenize(text: str) -> List[str]:
    """
        The function iterates through every word in the entire text,
        extracts only numbers and words from it,
        adds the resulting word to the list, and returns it.
    """

    tokens: List[str] = []

    for word in WORD_RE.findall(text):
        parts = [
            p
            for p in re.split(r"_+", CAMEL_RE.sub("_", word))
            if p
        ]
        whole = word.lower().strip("_")

        if len(parts) > 1 and whole:
            tokens.append(whole)

        tokens.extend(p.lower() for p in parts)

    tokens = [
        t
        for t in tokens
        if t not in STOP_WORDS
    ]

    return _STEMMER.stemWords(tokens)

    # return tokens
