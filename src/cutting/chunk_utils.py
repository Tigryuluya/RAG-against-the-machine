"""Shared helpers: turn units of text into size-limited chunks.

All positions are character offsets into the ORIGINAL file text, so that
``text[start:end]`` is always exactly the chunk.
"""

from typing import List, Tuple

from ..wrapper.models import Chunk

Span = Tuple[int, int]
# (start, end, starts_section): a piece of text that should not be cut
# unless it is too big. ``starts_section`` marks a heading / def / class.
Unit = Tuple[int, int, bool]


def hard_split(text: str, start: int, end: int, max_size: int) -> List[Span]:
    """
        Получаем текст, так же работаем как в языке C,
        когда указателями нужно было выбрать диапазон для работы с текстом,
        здесь та же система, нам дают начало строки и конец строки,
        и так же максимальное количество символов сколько должно моместиться.

        Суть этой функции, разделить части которые были отмеченны по частям,
        на более мелкие части что бы не превышать лимит на чанк.

        В результате возращаем список диапазонов (start, end),
        указывающих на части исходного текста..
    """

    spans: List[Span] = []
    cur = start
    pos = start

    for line in text[start:end].splitlines(keepends=True):
        line_end = pos + len(line)

        if (line_end - cur) > max_size and pos > cur:
            spans.append((cur, pos))

            cur = pos

        while (line_end - cur) > max_size:  # a single giant line
            spans.append((cur, cur + max_size))

            cur += max_size

        pos = line_end

    if end > cur:
        spans.append((cur, end))

    return spans


def pack_units(
        text: str,
        units: List[Unit],
        max_size: int,
        min_size: int
) -> List[Span]:
    """
        Склеиваем части из `units` в чанки.
        И отдаёт новый сгрупированный вид под чанк.
    """

    # На вход мы получаем исходный текст,
    # список из units который был уже разбит на части,
    # максимальное и минимальное количество символов в 1 чанке.

    # (-1) - это значит что чанка пока нет.

    # Пример для одного unit:
    #     если сам unit больше `max_size`,
    #     Закрываем текущий чанк (если он есть),
    #     и этот unit режим на более мелкие
    #     части с помощью функции `hard_split`,
    #     Дальше идём к следущему unit.

    #     если текущего чанка нет, тогда начинаем егос  этого unit.

    #     в остальных случаях, можно ли присоединить
    #     к этому чанку дополнительный unit:
    #         `too_big`: если присоединить чанк превысит `max_size`.
    #         `new_section`: `unit` начинает новый раздел
    #         и текущий чанк уже не слишком мал.
    #         если выполняеться одно из условий, тогда закрываем
    #         текущий чанк и начинаем новый с этого unit.
    #         В другом случае двигаем `cur_end`

    #     после цикла закрываем оставшийся чанк,
    #     который не был посчитан через `units`.

    spans: List[Span] = []
    cur_start = -1
    cur_end = -1

    for (start, end, starts_section) in units:
        if (end - start) > max_size:  # this unit alone is too big
            if cur_start >= 0:
                spans.append((cur_start, cur_end))

                cur_start = -1

            spans.extend(hard_split(text, start, end, max_size))

            continue

        if cur_start < 0:
            cur_start, cur_end = start, end

            continue

        too_big = end - cur_start > max_size
        new_section = starts_section and (cur_end - cur_start) >= min_size

        if too_big or new_section:
            spans.append((cur_start, cur_end))

            cur_start, cur_end = start, end
        else:
            cur_end = end

    if cur_start >= 0:
        spans.append((cur_start, cur_end))

    return spans


def spans_to_chunks(
        text: str,
        spans: List[Span],
        file_path: str
) -> List[Chunk]:
    """
        Получаем исходный текст,
        и финальный список из `spans` и так же `path` -
        до файла в котором находиться данный текст.

        Перебиваем все `spans` и по ним делим исходный
        текст на чанки и сохраняем как структуру,
        которая была представленная в subject в данном задании.

        и возращаем наши чанки.
    """

    chunks: List[Chunk] = []

    for start, end in spans:
        piece = text[start:end]
        stripped = piece.strip()

        if not stripped:
            continue

        start += len(piece) - len(piece.lstrip())
        end = start + len(stripped)

        chunks.append(Chunk(
            file_path=file_path,
            first_character_index=start,
            last_character_index=end,
            text=text[start:end]
        ))

    return chunks
