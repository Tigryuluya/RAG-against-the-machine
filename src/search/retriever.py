import json
import pickle
import bm25s
from pathlib import Path
from typing import List, Tuple

from ..index.bm25 import tokenize
from ..helper.errors import RagError
from ..index.indexer import BM25_FILE, CHUNKS_FILE
from ..wrapper.models import Chunk, MinimalSource


class Retriever:
    def __init__(self, processed_dir: str | Path = "data/processed") -> None:
        directory = Path(processed_dir)
        chunks_path = directory / CHUNKS_FILE
        bm25_path = directory / "bm25_index"

        if not chunks_path.is_file() or not bm25_path.is_dir():
            raise RagError(
                f"no index found in {directory}: "
                f"run the 'index' command first")

        try:
            with open(chunks_path, encoding="utf-8") as file:
                raw = json.load(file)

            self.chunks = [Chunk.model_validate(item) for item in raw]
            self.bm25 = bm25s.BM25.load(str(bm25_path))
        except (
                #  ValidationError наследуеться от ValueError
                OSError,
                ValueError,
                pickle.UnpicklingError,  # handler from load()
                EOFError
        ) as exc:
            raise RagError(
                f"index in {directory} is corrupted "
                f"({exc}): run the 'index' command again"
            ) from exc

    def search_chunks(self, query: str, k: int) -> List[Tuple[Chunk, float]]:
        """
            Top-k chunks with their BM25 score (empty for degenerate input).
        """

        if k <= 0 or not query.strip():
            return []

        tokens = tokenize(query)

        if not tokens:
            return []

        indices, scores = self.bm25.retrieve([tokens], k=k)

        return [
            (self.chunks[int(i)], float(score))
            for i, score in zip(indices[0], scores[0])
        ]

    def search(self, query: str, k: int) -> List[MinimalSource]:
        """
            Top-k source locations for a query.
        """

        return [
            c.to_source()
            for c, _ in self.search_chunks(query, k)
        ]