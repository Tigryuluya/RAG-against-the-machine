import functools
import sys
from pathlib import Path
from typing import Any, Callable, List

from tqdm import tqdm

from ..helper.errors import RagError
from ..helper.evaluate import recall_at_k
from ..answer.generator import Generator
from ..index.indexer import build_index
from .models import (MinimalAnswer, MinimalSearchResults,
                     StudentSearchResults, StudentSearchResultsAndAnswer)
from ..search.retriever import Retriever
from ..helper.utils import (load_dataset, load_model, read_source_text,
                            save_model)

# RAW_DIR = "data/test"
RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"


def _safe(func: Callable[..., Any]) -> Callable[..., Any]:
    """
        This is a decorator, a wrapper for catching errors
        if they occur in the code.
        It’s logical to ask why we don’t just create one in the main function,
        and the answer is quite simple: since we’re using Fire (the library),
        it can intercept certain errors on its
        own and handle them in its own way,
        but we need our own logic for how we’ll handle them.

        Decorators were introduced in Python module 10, if I’m not mistaken.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except RagError as error:
            print(f"Error: {error}", file=sys.stderr)

            sys.exit(1)
        except KeyboardInterrupt:
            print("Interrupted.", file=sys.stderr)
            sys.exit(130)
        except Exception as error:  # last line of defence
            print(f"Unexpected error ({type(error).__name__}): {error}",
                  file=sys.stderr)
            sys.exit(1)

    return wrapper


def _check_k(k: Any) -> int:
    """
        Validate the --k argument.
    """

    if isinstance(k, bool) or not isinstance(k, int):
        raise RagError(f"k must be an integer, got {k!r}")

    if k < 0:
        raise RagError(f"k must be >= 0, got {k}")

    return k


def _parse_ks(ks: Any) -> list[int] | None:
    if isinstance(ks, (tuple, list)):
        items = list(ks)
    else:
        items = [
            x
            for x in str(ks).split(",")
            if x.strip()
        ]

    try:
        k_list = [
            int(x)
            for x in items
        ]
    except (ValueError, TypeError) as exc:
        raise RagError(f"invalid ks list: {ks!r}") from exc

    if not k_list or any(x <= 0 for x in k_list):
        raise RagError("ks must be positive integers, e.g. 1,3,5,10")

    return k_list


def _context(source_label: str, text: str) -> tuple[str, str]:
    return source_label, text


class RagCLI:
    """
        It's simply a container through which Fire (Library)
        interacts in order to call a method.
        You can read a little more about this
        in the section where this class is called.
    """

    @_safe
    def index(self, max_chunk_size: int = 2000, raw_dir: str = RAW_DIR,
              processed_dir: str = PROCESSED_DIR) -> None:
        """
            This method indexes all files
            it can find in the specified path,
            splits all text into chunks,
            then sends the chunks for tokenization,
            and then, using the BM25 algorithm, searches for words that appear
            as words and creates an index for each word,
            saves all the data to a binary file,
            so that in the future there will be no need
            to recalculate everything for all the chunks;
            for a couple hundred files, this won’t be noticeable,
            but if you take a huge database of all files—
            for example, if you take all the Windows documentation and code—
             , I’d guess it would come to a couple of gigabytes,
              and yes, we save it all quite simply.
            .py and .md files
        """

        if isinstance(max_chunk_size, bool) or not isinstance(max_chunk_size,
                                                              int):
            raise RagError("max_chunk_size must be an integer")

        count = build_index(raw_dir, processed_dir, max_chunk_size)

        print(
            f"Ingestion complete! Indexed {count} "
            f"chunks under {processed_dir}/")

    @_safe
    def search(self, query: Any, k: int = 10,
               processed_dir: str = PROCESSED_DIR) -> dict[str, Any]:
        """
            Print the top-k sources for one query.
        """

        k = _check_k(k)
        text = str(query)
        sources = []

        if not text.strip():
            print("Empty query: nothing to search.", file=sys.stderr)

            return {
                "sources": []
            }

        for src in Retriever(processed_dir).search(text, k):
            data = (f"{src.file_path} [{src.first_character_index}: "
                    f"{src.last_character_index}]")

            sources.append(data)
            print(data)

        return {
            "sources": sources,
        }

    @_safe
    def search_dataset(self, dataset_path: str, k: int = 10,
                       save_directory: str = "data/output/search_results",
                       processed_dir: str = PROCESSED_DIR) -> None:
        """
            Run search over for all questions from file and then save in model.
        """

        k = _check_k(k)
        dataset = load_dataset(dataset_path)
        retriever = Retriever(processed_dir)
        results: List[MinimalSearchResults] = []

        for q in tqdm(dataset.rag_questions, desc="Searching",
                      unit="question"):
            results.append(MinimalSearchResults(
                question_id=q.question_id,
                question=q.question,
                retrieved_sources=retriever.search(q.question, k)
            ))

        output = Path(save_directory) / Path(dataset_path).name

        save_model(output, StudentSearchResults(search_results=results, k=k))

        print(f"Saved student_search_results to {output}")

    @_safe
    def answer(self, query: Any, k: int = 5,
               processed_dir: str = PROCESSED_DIR) -> dict[str, Any]:
        """
            Retrieve k chunks for a query and answer it with Qwen3-0.6B.
        """

        # k - релевантность не популярность
        k = _check_k(k)
        text = str(query)

        if not text.strip():
            print("Empty query: nothing to answer.", file=sys.stderr)

            return {
                "answer": "",
                "sources": []
            }

        hits = Retriever(processed_dir).search_chunks(text, k)

        contexts = [
            _context(
                f"{c.file_path} "
                f"[{c.first_character_index}:{c.last_character_index}]",
                c.text)
            for c, _ in hits
        ]

        answer = Generator().answer(text, contexts)

        print(answer)
        print("\nSources:")

        sources = []
        for label, _ in contexts:
            sources.append(label)

            print(f"  {label}")

        return {
            "answer": answer,
            "sources": sources,
        }

    @_safe
    def answer_dataset(
            self,
            student_search_results_path: str,
            save_directory: str = "data/output/search_results_and_answer"
    ) -> None:
        """
            Generate answers for from our model
            (from function search_dataset) and with LLM answer to questions
        """

        data = load_model(student_search_results_path, StudentSearchResults)
        generator = Generator()
        answers: List[MinimalAnswer] = []
        total = len(data.search_results)

        print(f"Loaded {total} questions")

        for res in tqdm(data.search_results, desc="Answering",
                        unit="question"):
            contexts = [
                _context(
                    f"{s.file_path} "
                    f"[{s.first_character_index}: {s.last_character_index}]",
                    read_source_text(s)
                )
                for s in res.retrieved_sources
            ]

            contexts = [
                c
                for c in contexts
                if c[1].strip()
            ]

            answers.append(MinimalAnswer(
                question_id=res.question_id, question=res.question,
                retrieved_sources=res.retrieved_sources,
                answer=generator.answer(res.question, contexts))
            )

        out = Path(save_directory) / Path(student_search_results_path).name

        save_model(out, StudentSearchResultsAndAnswer(search_results=answers,
                                                      k=data.k))

        print(f"Saved student_search_results_and_answer to {out}")

    @_safe
    def evaluate(self, student_search_results_path: str, dataset_path: str,
                 ks: str = "1,3,5,10") -> None:
        """
            Print recall@k of saved results against a ground-truth dataset.
        """

        k_list = _parse_ks(ks)

        if not k_list:
            raise RagError("ks is empty.")

        results = load_model(student_search_results_path, StudentSearchResults)
        truth = load_dataset(dataset_path)
        recalls = recall_at_k(results, truth, k_list)

        print(f"Questions evaluated: {len(results.search_results)}\n")

        for k_value, value in recalls.items():
            print(f"Recall@{k_value}: {value:.3f} ({value:.1%})")
