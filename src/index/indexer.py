import json
import os
import bm25s
from pathlib import Path
from typing import Callable, Dict, List

from tqdm import tqdm

from .bm25 import tokenize
from ..helper.errors import RagError
from ..cutting.md_chunker import chunk_markdown
from ..wrapper.models import Chunk
from ..cutting.py_chunker import chunk_python
from ..helper.utils import read_text
from ..hybrid import build_embeddings

MAX_ALLOWED_CHUNK = 2000
MIN_ALLOWED_CHUNK = 50
CHUNKS_FILE = "chunks.json"
BM25_FILE = "bm25.pkl"

ChunkFn = Callable[[str, str, int, int], List[Chunk]]
CHUNKERS: Dict[str, ChunkFn] = {
    ".py": chunk_python,
    ".md": chunk_markdown,
    ".txt": chunk_markdown,
}
SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
}


def list_corpus_files(raw_dir: Path) -> List[Path]:
    """
        It iterates through all the files in the directory,
        saves all the files we want (the ones stored in the variable),
        and also converts the file extensions
        so that they all match a single format.
        Then it stores this in a variable, which we simply return later.
    """

    files: List[Path] = []

    for root, dirs, names in os.walk(raw_dir):
        dirs[:] = sorted(_dir for _dir in dirs if _dir not in SKIP_DIRS)

        for name in sorted(names):
            if Path(name).suffix.lower() in CHUNKERS:
                files.append(Path(root) / name)

    return files


def chunk_file(path: Path, max_size: int) -> List[Chunk]:
    """
        We find a handler for a specific file,
        and perform the “changing” operation for each file type.
    """

    chunker = CHUNKERS[path.suffix.lower()]
    text = read_text(path)
    corpus_path: str = Path(os.path.relpath(path)).as_posix()

    # (max_size // 4) - Round down and convert to int
    min_size = min(300, (max_size // 4))

    return chunker(text, corpus_path, max_size, min_size)


def index_text(c: Chunk) -> str:
    return f"{Path(c.file_path).with_suffix('').as_posix()} {c.text}"


def build_index(
        raw_dir: str | Path,
        processed_dir: str | Path,
        max_chunk_size: int = MAX_ALLOWED_CHUNK
) -> int:
    """
        We retrieve all the files found,
        chunk the files and then tokenize them,
        send them to bm25 to perform the calculations,
        save the results to a file,
        and return the number of chunks.
    """

    if not MIN_ALLOWED_CHUNK <= max_chunk_size <= MAX_ALLOWED_CHUNK:
        raise RagError(
            f"max_chunk_size must be between {MIN_ALLOWED_CHUNK} "
            f"and {MAX_ALLOWED_CHUNK}, got {max_chunk_size}"
        )

    raw = Path(raw_dir)

    if not raw.is_dir():
        raise RagError(f"corpus directory not found: {raw}")

    files = list_corpus_files(raw)

    if not files:
        raise RagError(f"no (.py/.md/.txt) files found under {raw}")

    chunks: List[Chunk] = []

    # tqdm используеться для визуального эффекта, не более.
    for path in tqdm(files, desc="Chunking", unit="file"):
        try:
            chunks.extend(chunk_file(path, max_chunk_size))
        except OSError as error:
            tqdm.write(f"skipped {path}: {error}")

    corpus_tokens = [
        tokenize(index_text(c))
        for c in tqdm(chunks, desc="Tokenizing", unit="chunk")
    ]

    output = Path(processed_dir)
    bm25 = bm25s.BM25()

    bm25.index(corpus_tokens)
    build_embeddings(chunks, [index_text(c) for c in chunks], output)

    index_dir = output / "bm25_index"

    try:
        output.mkdir(parents=True, exist_ok=True)

        with open(output / CHUNKS_FILE, "w", encoding="utf-8") as file:
            json.dump(
                [
                    chunk.model_dump()
                    for chunk in chunks
                ],
                file,
                ensure_ascii=False
            )

        bm25.save(index_dir)
    except OSError as error:
        raise RagError(f"cannot write index to {output}: {error}") from error

    return len(chunks)
