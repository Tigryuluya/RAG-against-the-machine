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


class BM25:
    """
        This algorithm works on the principle that if a word occurs frequently,
        it should be averaged out.
        For example:
            We have a document in which the word `Python` appears 100 times
            and the word `exit` appears twice; we also have a second document,
            in which the word `Python` appears 5 times and `exit` appears once.

        Ultimately, our algorithm should choose the second option,
        since it contains fewer instances of `Python`
        and also fewer instances of `exit`. Of course, the search will work
        if we specify in the search query that we’re looking for these words,
        so that we have something to go by.

        This algorithm was taken from GitHub from the developer who created it.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1  # насыщенность
        self.b = b  # насколько важна длина
        self.n_docs = 0  # количество документов
        self.idf: Dict[str, float] = {}  # вес каждого слова
        self.postings: Dict[
            str,
            Tuple[
                npt.NDArray[numpy.int32],
                npt.NDArray[numpy.float32]
            ]
        ] = {}
        self.length_norm: npt.NDArray[numpy.float32] = numpy.zeros(
            0, dtype=numpy.float32
        )

    def fit(self, docs: List[List[str]]) -> None:
        """
            “docs” is a list of all documents
        """

        self.n_docs = len(docs)

        doc_len = numpy.array([len(d) for d in docs], dtype=numpy.float32)
        avgdl = float(doc_len.mean()) if self.n_docs else 1.0
        avgdl = avgdl or 1.0

        self.length_norm = (
                self.k1 * (1 - self.b + self.b * doc_len / avgdl)
        ).astype(numpy.float32)

        tmp: Dict[str, Dict[int, int]] = {}

        for doc_id, tokens in enumerate(docs):
            for tok in tokens:
                counts = tmp.setdefault(tok, {})
                counts[doc_id] = counts.get(doc_id, 0) + 1

        self.postings = {}
        self.idf = {}

        for term, counts in tmp.items():
            ids = numpy.fromiter(counts.keys(), dtype=numpy.int32)
            tfs = numpy.fromiter(counts.values(), dtype=numpy.float32)

            self.postings[term] = (ids, tfs)

            df = len(counts)

            self.idf[term] = math.log(
                1 + (self.n_docs - df + 0.5) / (df + 0.5)
            )

    def search(
            self,
            query_tokens: List[str], k: int
    ) -> List[Tuple[int, float]]:
        if k <= 0 or self.n_docs == 0:
            return []

        scores = numpy.zeros(self.n_docs, dtype=numpy.float32)

        for term in set(query_tokens):
            if term not in self.postings:
                continue

            ids, tfs = self.postings[term]
            scores[ids] += (self.idf[term] * tfs *
                            (self.k1 + 1) / (tfs + self.length_norm[ids]))

        k = min(k, self.n_docs)

        top = numpy.argpartition(-scores, k - 1)[:k]
        top = top[numpy.argsort(-scores[top], kind="stable")]

        return [
            (
                int(i),
                float(scores[i])
            )
            for i in top
            if scores[i] > 0
        ]

    def save(self, path: Path) -> None:
        with open(path, "wb") as file:
            pickle.dump(self.__dict__, file)

    @classmethod
    def load(cls, path: Path) -> "BM25":
        obj = cls()

        with open(path, "rb") as file:
            obj.__dict__.update(pickle.load(file))

        return obj
