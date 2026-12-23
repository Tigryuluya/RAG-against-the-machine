"""Python chunking: one unit per function / class, found with ``ast``."""

import ast
import re
from typing import List

from .chunk_utils import Unit, pack_units, spans_to_chunks
from ..wrapper.models import Chunk

NEWLINE_RE = re.compile(r"\r\n|\r|\n")
DEF_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _line_starts(text: str) -> List[int]:
    """Character offset where each line starts.

    ``ast`` only treats \\n, \\r\\n and \\r as line breaks, so we must use
    the same rule (``str.splitlines`` also splits on form feeds, etc.).
    """

    starts = [0]
    starts.extend(m.end() for m in NEWLINE_RE.finditer(text))

    return starts


def _start_char(node: ast.stmt, text: str, starts: List[int]) -> int:

    """Offset of the first line of a statement.

    Includes decorators and the comment lines right above the statement
    (written at the same indentation).
    """

    lines = [node.lineno]
    lines.extend(d.lineno for d in getattr(node, "decorator_list", []))
    idx = min(lines) - 1

    while idx > 0:
        raw = text[starts[idx - 1]:starts[idx]]
        stripped = raw.lstrip(" \t")
        indent = len(raw) - len(stripped)

        if stripped.startswith("#") and indent == node.col_offset:
            idx -= 1
        else:
            break

    return starts[idx]


def _collect(nodes: List[ast.stmt], lo: int, hi: int, text: str,
             starts: List[int], max_size: int, units: List[Unit]) -> None:
    """Turn consecutive statements covering text[lo:hi] into units."""

    bounds = [lo]

    for node in nodes[1:]:
        bounds.append(max(_start_char(node, text, starts), bounds[-1]))

    bounds.append(hi)

    for node, start, end in zip(nodes, bounds, bounds[1:]):
        if end <= start:
            continue

        if isinstance(node, ast.ClassDef) and end - start > max_size:
            _split_class(node, start, end, text, starts, max_size, units)
        else:
            units.append((start, end, isinstance(node, DEF_TYPES)))


def _split_class(node: ast.ClassDef, start: int, end: int, text: str,
                 starts: List[int], max_size: int, units: List[Unit]
                 ) -> None:
    """A big class becomes: header (docstring, attributes) + its methods."""

    first = next((i for i, n in enumerate(node.body)
                  if isinstance(n, DEF_TYPES)), None)

    if first is None:
        units.append((start, end, True))
        return

    method_start = max(_start_char(node.body[first], text, starts), start)

    if method_start > start:
        units.append((start, method_start, True))

    _collect(
        node.body[first:],
        method_start,
        end,
        text,
        starts,
        max_size,
        units
    )


def chunk_python(text: str, file_path: str, max_size: int = 2000,
                 min_size: int = 300) -> List[Chunk]:
    """Split Python source into chunks of <= ``max_size`` characters.

    Falls back to a plain line-based split if the file does not parse.
    """

    units: List[Unit] = []

    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        tree = None

    if tree is not None and tree.body:
        starts = _line_starts(text)
        _collect(tree.body, 0, len(text), text, starts, max_size, units)
    else:
        units.append((0, len(text), False))

    spans = pack_units(text, units, max_size, min_size)

    return spans_to_chunks(text, spans, file_path)
