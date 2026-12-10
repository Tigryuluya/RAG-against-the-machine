from typing import Dict, List

from .errors import RagError
from ..wrapper.models import (AnsweredQuestion, MinimalSource, RagDataset,
                              StudentSearchResults)

IOU_THRESHOLD = 0.05


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """
        Intersection over union of two character ranges (0 if other file).
    """

    if a.file_path != b.file_path:
        return 0.0

    inter = (min(a.last_character_index, b.last_character_index) -
             max(a.first_character_index, b.first_character_index))

    if inter <= 0:
        return 0.0

    union = (
            max(a.last_character_index, b.last_character_index) -
            min(a.first_character_index, b.first_character_index))

    return inter / union


def is_found(gold: MinimalSource, retrieved: List[MinimalSource]) -> bool:
    """
        A gold source is found if a retrieved one overlaps it enough.
    """

    return any(
        iou(gold, r) > IOU_THRESHOLD
        for r in retrieved
    )


def recall_at_k(
        results: StudentSearchResults,
        truth: RagDataset, ks: List[int]
) -> Dict[int, float]:
    """
        Average, over questions, of the share of gold sources found.
    """

    gold_by_id: Dict[str, AnsweredQuestion] = {}

    for question in truth.rag_questions:
        if isinstance(question, AnsweredQuestion):
            gold_by_id[question.question_id] = question

    if not gold_by_id:
        raise RagError("the dataset has no ground-truth sources: "
                       "pass an AnsweredQuestions dataset")

    totals = {
        k: 0.0
        for k in ks
    }
    evaluated = 0

    for result in results.search_results:
        gold = gold_by_id.get(result.question_id)

        if gold is None or not gold.sources:
            continue

        evaluated += 1

        for k in ks:
            top = result.retrieved_sources[:k]
            found = sum(
                is_found(g, top)
                for g in gold.sources
            )
            totals[k] += found / len(gold.sources)

    if evaluated == 0:
        raise RagError("no question of the search results matches "
                       "the dataset (check the question ids)")

    return {
        k: totals[k] / evaluated
        for k in ks
    }

# def recall_at_k(
# results: StudentSearchResults,
# truth: RagDataset, ks: List[int]) -> Dict[int, float]:
#     """
#         Average, over questions, of the share of gold sources found.
#     """
#
#     Просто инициализует Dict с внутреней структурой
#     gold_by_id: Dict[str, AnsweredQuestion] = {}
#
#     Перебираем все вопросы из ответов которые нам предоставили для проверки,
#     проверяем что тип равняеться AnsweredQuestion, если да
#     тогда добавляем в нашу переменную с нашим айди и сам вопрос.
#     for question in truth.rag_questions:
#         if isinstance(question, AnsweredQuestion):
#             gold_by_id[question.question_id] = question
#
#     Затем проверяем что вообще что-то нашло или нет,
#     если нет тогда мы просто отдаём ошибку
#     if not gold_by_id:
#         raise RagError("the dataset has no ground-truth sources:
#         pass an AnsweredQuestions dataset")
#
#     Затем как бы создаём пустой лист из таких же данных
#     которые нам передали в ks, и ниже инициализируем переменную evaluated
#     totals = {
#         k: 0.0
#         for k in ks
#     }
#     evaluated = 0
#
#     Затем перебираем все наши результаты
#     (которые мы ранее нашли через нашу раг систему)
#     for result in results.search_results:
#         Находим в нашем Dict запись по айди,
#         по айди только уже из нашего листа
#         gold = gold_by_id.get(result.question_id)
#
#         Здесь проверяем что вообще смогли найти,
#         если нет тогда мы пропускаем,
#         и так же проверяем на то смогла ли система раг найти части в тексте
#         if gold is None or not gold.sources:
#             continue
#
#         После того как запись нашлась мы прибавляем 1 к evaluated
#         evaluated += 1
#
#         Перебираем на ks, на данный момент не понял что это такое,
#         да это список того что бы передали к примеру: "1,3,5,10",
#         и так у нас будет 4 итерации
#         for k in ks:
#             Для каждой итерации я инициалзирую переменные,
#             такие как top и found
#             В top я выделяю все эленменты только до значения
#             которое было передданное к примеру "1,3,5,10"
#             top = result.retrieved_sources[:k]
#
#             Затем мы ищем в наших ответах а точнее в
#             именно в одном элементе по итерации,
#             и из элемента обращаемся к переменной .sources и из него
#             делаем -итератор и каждое значение перебираем
#             и отправляем в функцию is_found,
#             туда отправляем итерацию из .sources
#             и вторым аргументом отправляем retrieved_sources из провроса.
#             и в функции is_found мы сверяем данные,
#             например путь сходиться или нет, и присваиваем значения,
#             или балы кому как удобнее, так же сверяем строки,
#             что было немного пхоже, потому что может быть разница
#             небольшая в счении по чанкам.
#             found = sum(
#                 is_found(g, top)
#                 for g in gold.sources
#             )
#             затем когда посчитали результат,
#             мы сумируем сколько получилось правдой и сколько нет,
#             и затем полученно число делим на сколько существует всего
#             ответов в результате, что бы почитать
#             на сколько отвеченно правильно
#             totals[k] += found / len(gold.sources)
#
#     затем проверяем, если небыли обработанные вопросы,
#     тогда возращаем ошибку
#     if evaluated == 0:
#         raise RagError("no question of the search results
#         matches the dataset (check the question ids)")
#
#     и в конце функции отправляем результат в Dict формате,
#     и котором снова для каждого значения вычисляем,
#     перебор всех ks и вычисляем значение на каждый вопрос,
#     и тем сколько было проверок всего
#     return {
#         k: totals[k] / evaluated
#         for k in ks
#     }
