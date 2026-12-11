import math
import pickle
import re
from pathlib import Path
from typing import Dict, List, Tuple
import numpy.typing as npt
import numpy

WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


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

    return tokens