"""Recall@k computation (our own version of the moulinette metric)."""

from typing import Dict, List

from .errors import RagError
from ..wrapper.models import (AnsweredQuestion, MinimalSource, RagDataset,
                     StudentSearchResults)

IOU_THRESHOLD = 0.05


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """Intersection over union of two character ranges (0 if other file)."""
    if a.file_path != b.file_path:
        return 0.0
    inter = min(a.last_character_index, b.last_character_index) - max(
        a.first_character_index, b.first_character_index)
    if inter <= 0:
        return 0.0
    union = (max(a.last_character_index, b.last_character_index)
             - min(a.first_character_index, b.first_character_index))
    return inter / union


def is_found(gold: MinimalSource, retrieved: List[MinimalSource]) -> bool:
    """A gold source is found if a retrieved one overlaps it enough."""
    return any(iou(gold, r) > IOU_THRESHOLD for r in retrieved)


def recall_at_k(results: StudentSearchResults, truth: RagDataset,
                ks: List[int]) -> Dict[int, float]:
    """Average, over questions, of the share of gold sources found."""
    gold_by_id: Dict[str, AnsweredQuestion] = {}
    for q in truth.rag_questions:
        if isinstance(q, AnsweredQuestion):
            gold_by_id[q.question_id] = q
    if not gold_by_id:
        raise RagError("the dataset has no ground-truth sources: pass an "
                       "AnsweredQuestions dataset")

    totals = {k: 0.0 for k in ks}
    evaluated = 0
    for res in results.search_results:
        gold = gold_by_id.get(res.question_id)
        if gold is None or not gold.sources:
            continue
        evaluated += 1
        for k in ks:
            top = res.retrieved_sources[:k]
            found = sum(is_found(g, top) for g in gold.sources)
            totals[k] += found / len(gold.sources)
    if evaluated == 0:
        raise RagError("no question of the search results matches the "
                       "dataset (check the question ids)")
    return {k: totals[k] / evaluated for k in ks}
