"""File and JSON helpers with user-friendly error handling."""

import json
from pathlib import Path
from typing import Any, Type, TypeVar

from pydantic import BaseModel, ValidationError

from .errors import RagError
from ..wrapper.models import MinimalSource, RagDataset

T = TypeVar("T", bound=BaseModel)


def read_text(path: Path) -> str:
    """
        Read a file as text WITHOUT touching line endings.

        ``newline=""`` keeps ``\\r\\n`` as is, so character offsets match the
        real file content.
    """

    with open(path, encoding="utf-8", errors="replace", newline="") as file:
        return file.read()


def read_json(path: str | Path) -> Any:
    """
        Load a JSON file; raise RagError with a clear message on failure.
    """

    p = Path(path)

    if not p.is_file():
        raise RagError(f"file not found: {p}")

    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise RagError(f"malformed JSON in {p}: {exc}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise RagError(f"cannot read {p}: {exc}") from exc


def load_model(path: str | Path, model: Type[T]) -> T:
    """
        Load a JSON file and validate it with a pydantic model.
    """

    data = read_json(path)

    try:
        return model.model_validate(data)
    except OSError as error:
        raise RagError(
            f"cannot load {path}: {error}\n Hint: the model needs about 1.5 GB"
            f"of free disk space.\nIf your home directory is small, "
            f"set HF_HOME to a bigger directory first, e.g. "
            f"export HF_HOME=$HOME/goinfre/hf_cache") from error
    except ValidationError as error:
        raise RagError(
            f"{path} has an invalid format: {error.error_count()} "
            f"validation error(s)") from error


def load_dataset(path: str | Path) -> RagDataset:
    """
        Load a question dataset (a bare list of questions is accepted).
    """

    data = read_json(path)

    if isinstance(data, list):
        data = {
            "rag_questions": data
        }

    try:
        return RagDataset.model_validate(data)
    except ValidationError as error:
        raise RagError(
            f"{path} is not a valid dataset: {error.error_count()} "
            f"validation error(s)") from error


def save_model(path: Path, model: BaseModel) -> None:
    """
        Write data to a file
    """

    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            f.write(
                model.model_dump_json(indent=2))  # indent - set space in file
    except OSError as exc:
        raise RagError(f"cannot write {path}: {exc}") from exc


def read_source_text(source: MinimalSource) -> str:
    """
        Return the text a MinimalSource points to (empty if unreadable).
    """

    path = Path(source.file_path)

    if not path.is_file():
        return ""

    text = read_text(path)

    start = source.first_character_index
    end = source.last_character_index

    return text[start:end]
