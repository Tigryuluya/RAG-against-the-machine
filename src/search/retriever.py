import json
import pickle
import bm25s
from pathlib import Path
from typing import List, Tuple

from ..index.bm25 import tokenize
from ..helper.errors import RagError
from ..index.indexer import CHUNKS_FILE
from ..wrapper.models import Chunk, MinimalSource
from ..hybrid import load_embeddings, semantic_top, rrf, EMB_FILE


class Retriever:
    def __init__(self, processed_dir: str | Path = "data/processed") -> None:
        directory = Path(processed_dir)
        chunks_path = directory / CHUNKS_FILE
        bm25_path = directory / "bm25_index"

        if (not chunks_path.is_file() or not bm25_path.is_dir()
                or not (directory / EMB_FILE).is_file()):
            raise RagError(
                f"no index found in {directory}: "
                f"run the 'index' command first"
            )

        try:
            with open(chunks_path, encoding="utf-8") as file:
                raw = json.load(file)

            self.chunks = [Chunk.model_validate(item) for item in raw]
            self.bm25 = bm25s.BM25.load(str(bm25_path))
            self.emb, self.ids = load_embeddings(directory)
        except (OSError, ValueError, pickle.UnpicklingError, EOFError) as exc:
            raise RagError(
                f"index in {directory} is corrupted "
                f"({exc}): run the 'index' command again"
            ) from exc

    def search_chunks(self, query: str, k: int) -> List[Tuple[Chunk, float]]:
        """Top-k chunks (hybrid BM25 + embeddings) with their RRF score."""

        if k <= 0 or not query.strip():
            return []

        tokens = tokenize(query)

        if not tokens:
            return []

        pool = min(max(20, k), len(self.chunks))
        indices, _ = self.bm25.retrieve([tokens], k=pool)
        bm25_top = [int(i) for i in indices[0]]
        sem_top = semantic_top(query, self.emb, self.ids, pool)

        ranked = rrf([bm25_top, sem_top])[:k]

        return [(self.chunks[i], 0.0) for i in ranked]

    def search(self, query: str, k: int) -> List[MinimalSource]:
        """Search for matches to the user's query and return
        all relevant results based on the specified number"""

        return [
            MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index,
            )

            for chunk, _ in self.search_chunks(query, k)
        ]
