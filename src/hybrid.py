from pathlib import Path
from typing import List, TYPE_CHECKING, Optional, cast, Tuple, Sequence
from numpy.typing import NDArray
from src.wrapper.models import Chunk

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMB_FILE = "embeddings.npy"
DOC_ID_FILE = "emb_ids.npy"
RRF_K = 60
_model: Optional["SentenceTransformer"] = None


if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def get_model() -> "SentenceTransformer":
    """We load the model once, not for every request."""

    global _model

    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(MODEL_NAME, device="cpu")
        _model.max_seq_length = 128

    return _model


def build_embeddings(
        chunks: List[Chunk],
        texts: Sequence[str],
        out_dir: Path,
) -> None:
    """We'll only embed non-.py chunks (docs). The code remains on BM25."""

    ids = [
        i
        for i, c in enumerate(chunks)
        if Path(c.file_path).suffix != ".py"
    ]

    emb = get_model().encode(
        [texts[i] for i in ids],
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    np.save(out_dir / EMB_FILE, emb.astype(np.float32))
    np.save(out_dir / DOC_ID_FILE, np.array(ids, dtype=np.int64))


def load_embeddings(
        out_dir: Path
) -> Tuple[NDArray[np.float32], NDArray[np.int64]]:
    # return np.load(out_dir / EMB_FILE), np.load(out_dir / DOC_ID_FILE)

    return (
        cast(NDArray[np.float32], np.load(out_dir / EMB_FILE)),
        cast(NDArray[np.int64], np.load(out_dir / DOC_ID_FILE)),
    )


def semantic_top(
        query: str,
        emb: NDArray[np.float32],
        ids: NDArray[np.int64],
        n: int,
) -> List[int]:
    q = get_model().encode([query], normalize_embeddings=True)[0]
    order = np.argsort(-(emb @ q))[:n]

    return cast(List[int], ids[order].tolist())


def rrf(rankings: List[List[int]], k: int = 60) -> List[int]:
    """We combine the lists of chunk indices
    using the formula Σ 1/(k + rank)."""

    score: dict[int, float] = {}

    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + rank + 1)

    return sorted(score, key=lambda i: score[i], reverse=True)
