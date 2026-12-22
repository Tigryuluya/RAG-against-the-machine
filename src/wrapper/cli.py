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
    Wrap a function with centralized exception handling.

    Catches RagError, KeyboardInterrupt and unexpected exceptions,
    prints an appropriate error message to stderr and terminates
    the application with the corresponding exit code.

    Args:
        func (Callable[..., Any]): Function to wrap.

    Returns:
        Callable[..., Any]: Wrapped function with exception handling.
    """

    # decorator сохраняет метаданные оригинальной
    # функции после её оборачивания.
    # For example: .__name__, .__doc__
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
        except Exception as error:
            print(f"Unexpected error ({type(error).__name__}): {error}",
                  file=sys.stderr)
            sys.exit(1)

    return wrapper


def _check_k(k: Any) -> int:
    """
    Validate the --k argument.

    Args:
        k (Any): Any value.

    Return:
        int: Validated integer.

    Raise:
        RagError: If bool,not int or not positive.
    """

    if isinstance(k, bool) or not isinstance(k, int):
        raise RagError(f"k must be an integer, got {k!r}")

    if k < 0:
        raise RagError(f"k must be >= 0, got {k}")

    return k


def _parse_ks(ks: Any) -> list[int] | None:
    """
    Parsing and convert ks, from list or string into list.

    Args:
        ks (Any): List or string of source with numbers inside.

    Rreturn:
        list[int] | None: A list of numbers.

    Raises:
        RagError: If value of ks is not a int or not positive.
    """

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


def _pack_context(source_label: str, text: str) -> tuple[str, str]:
    """
        Pack input variables into a tuple.

        Args:
            source_label (str): Label identifying the source.
            text (str): Input text.

        Returns:
            tuple[str, str]: A tuple containing source_label and text.
    """

    return source_label, text


class RagCLI:
    """
    Command-line interface for the RAG application.

    Provides commands for indexing documents, searching
    through the knowledge base and querying the language model.
    """

    @_safe
    def index(
            self,
            max_chunk_size: int = 2000,
            raw_dir: str = RAW_DIR,
            processed_dir: str = PROCESSED_DIR
    ) -> None:
        """
        Build a document index from the specifed source directory.

        Split documents into  chunks according to max_chunk_size
        and store the processed data in the specified directory.

        Args:
            max_chunk_size (int): Maximum size of each document chunk.
            raw_dir (str): Directory containing the source documents.
            processed_dir (str): Directory where processed documents
                and the index will be stored.

        Raises:
            RagError: If max_chunk_size is not an integer.
        """

        if isinstance(max_chunk_size, bool) or not isinstance(max_chunk_size,
                                                              int):
            raise RagError("max_chunk_size must be an integer")

        count = build_index(raw_dir, processed_dir, max_chunk_size)

        print(f"Ingestion complete! Indexed {count} chunks "
              f"under {processed_dir}/")

    @_safe
    def search(
            self,
            query: Any,
            k: int = 10,
            processed_dir: str = PROCESSED_DIR
    ) -> dict[str, list[str]]:
        """
        Search for the most relevant document chinks.

        Retrieves the top-k matching sources for the given query,
        prints their file paths and character positions, and returns
        them as a directionary.

        Args:
            query (Any): Search query. Converted to a string before seaching.
            k (int): Maximum number of sources to retrieve.
            processed_dir (str): Directory containing the processed documents.

        Results:
            dict[str, list[str]]: Dictoinary containing the retrived sources.
                Returns an empty list if the query is empty.
        """

        k = _check_k(k)
        text = str(query)
        sources = []

        if not text.strip():
            print("Empty query: nothing to search.", file=sys.stderr)

            return {
                "sources": []
            }

        retriever = Retriever(processed_dir)

        for src in retriever.search(text, k):
            data = (f"{src.file_path} [{src.first_character_index}: "
                    f"{src.last_character_index}]")

            sources.append(data)
            print(data)

        return {
            "sources": sources,
        }

    @_safe
    def search_dataset(
            self,
            dataset_path: str,
            k: int = 10,
            save_directory: str = "data/output/search_results",
            processed_dir: str = PROCESSED_DIR
    ) -> None:
        """
        Run search over for all questions from file and then save in model.

        Loads a dataset, retrieves the top-k relevant sources for
        each question and stores the search results in a serialized file.

        Args:
            dataset_path (str): Path to the dataset containing questions.
            k (int): Maximum number of sources to retrieve per question.
            save_directory (str): Directory where search results will be saved.
            processed_dir (str):Directory containing the proxessed documents
                used by the retriever.

        Raises:
            RagError: If k is invalid or the dataset connot be
                loaded or cannot save result.
        """

        k = _check_k(k)
        dataset = load_dataset(dataset_path)
        retriever = Retriever(processed_dir)
        results: List[MinimalSearchResults] = []

        for q in tqdm(
                dataset.rag_questions,
                desc="Searching",
                unit="question"
        ):
            results.append(MinimalSearchResults(
                question_id=q.question_id,
                question=q.question,
                retrieved_sources=retriever.search(q.question, k)
            ))

        output = Path(save_directory) / Path(dataset_path).name

        save_model(
            output,
            StudentSearchResults(search_results=results, k=k)
        )

        print(f"Saved student_search_results to {output}")

    @_safe
    def answer(
            self,
            query: Any,
            k: int = 5,
            processed_dir: str = PROCESSED_DIR
    ) -> dict[str, str | list[str]]:
        """
        Generate an answer using retrieved document context.

        Retrieves the top-k relevant document chunks for the given query,
            passed them as context to Qwen3-0.06B and generates an answer.
        Prints the answer and it's source references.

        Args:
            query: (Any): Search query. Converted to a string before seaching.
            k: (int): Maximum number of sources to retrieve.
            processed_dir: (str): Directory where processed documents
                and the index will be stored.

        Returns:
            dict[str, Any]: Dictionary containing the generated answer
                and a list of source refences. Returns an empty answer
                and an empty source list if the query is empty.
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
            _pack_context(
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

    # @_safe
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

        for res in tqdm(
                data.search_results,
                desc="Answering",
                unit="question"
        ):
            contexts = [
                _pack_context(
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

        save_model(
            out,
            StudentSearchResultsAndAnswer(search_results=answers, k=data.k)
        )

        print(f"Saved student_search_results_and_answer to {out}")

    @_safe
    def evaluate(
            self,
            student_search_results_path: str,
            dataset_path: str,
            ks: str = "1,3,5,10"
    ) -> None:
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

    def serve(
            self,
            host: str = "127.0.0.1",
            port: int = 8000,
            processed_dir: str = PROCESSED_DIR
    ) -> None:
        """Start the local HTTP API."""

        import uvicorn
        from src.api import create_app

        uvicorn.run(create_app(processed_dir), host=host, port=port)
