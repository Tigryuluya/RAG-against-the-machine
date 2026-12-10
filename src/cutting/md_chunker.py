"""Markdown / text chunking: headings, paragraphs and code fences."""

import re
from typing import List

from .chunk_utils import Unit, pack_units, spans_to_chunks
from ..wrapper.models import Chunk

FENCE_RE = re.compile(r"^\s*(```|~~~)")
HEADING_RE = re.compile(r"^#{1,6}\s")


def _split_units(text: str) -> List[Unit]:
    """
        Получаем весь текст (из файла) и нарезаем его на части,
        для того что бы определить где начало блока кода а где его конец,
        так же разделяем по заголовкам,
        и в конце возращаем список из всех разделений, таких как:
        начало, конец, и являеться это заголовком
    """

    units: List[Unit] = []

    start = 0
    is_heading = False
    in_fence = False
    pos = 0

    for line in text.splitlines(keepends=True):
        end = pos + len(line)

        if FENCE_RE.match(line):  # if this is block of code
            if not in_fence:  # a code block opens: close what came before
                if pos > start:
                    units.append((start, pos, is_heading))

                start, is_heading, in_fence = pos, False, True
            else:  # the code block closes: it is one unit
                units.append((start, end, False))

                start, is_heading, in_fence = end, False, False
        elif not in_fence:  # if we are not in code
            if HEADING_RE.match(line):
                if pos > start:
                    units.append((start, pos, is_heading))

                start, is_heading = pos, True

            elif not line.strip():  # blank line: paragraph ends
                units.append((start, end, is_heading))

                start, is_heading = end, False

        pos = end

    if len(text) > start:
        units.append(
            (
                start,
                len(text),
                is_heading
            )
        )

    return units


def chunk_markdown(
        text: str,
        file_path: str,
        max_size: int = 2000,
        min_size: int = 300
) -> List[Chunk]:
    """
        Разделить текст на фрагменты длиной
        не более max_size и не мениее min_size.
    """

    units = _split_units(text)
    spans = pack_units(text, units, max_size, min_size)

    return spans_to_chunks(text, spans, file_path)
