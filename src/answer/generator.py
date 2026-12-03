"""Answer generation with Qwen/Qwen3-0.6B (loaded lazily, only once)."""

import re
from typing import Any, Dict, List, Tuple

from ..helper.errors import RagError

MODEL_NAME = "Qwen/Qwen3-0.6B"
SYSTEM_PROMPT = (
    "You are an assistant that answers questions about the vLLM codebase "
    "and documentation. Answer ONLY from the context below. If the context "
    "does not contain the answer, say that you could not find it. Be "
    "concise and precise, and mention file names or identifiers when "
    "they help."
)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# (file_path with range, text) pairs, best first
Context = Tuple[str, str]


class Generator:
    """Wraps tokenizer + model; heavy imports happen on first use."""

    def __init__(self, model_name: str = MODEL_NAME,
                 max_context_tokens: int = 3000,
                 max_new_tokens: int = 300) -> None:
        self.model_name = model_name
        self.max_context_tokens = max_context_tokens
        self.max_new_tokens = max_new_tokens
        self._tokenizer: Any = None
        self._model: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from transformers.utils import logging as hf_logging
        except ImportError as exc:
            raise RagError("transformers/torch are not installed: run 'uv sync'") from exc

        hf_logging.disable_progress_bar()
        hf_logging.set_verbosity_error()

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name)
        except OSError as exc:
            raise RagError(f"cannot load {self.model_name}: {exc}") from exc

        self._model.eval()

        # greedy decoding: drop the sampling defaults to avoid warnings

        config = self._model.generation_config
        config.temperature = None
        config.top_p = None
        config.top_k = None

    def _fit_context(self, contexts: List[Context]) -> str:
        """Concatenate contexts in rank order within the token budget."""
        tokenizer = self._tokenizer
        blocks: List[str] = []
        used = 0
        for label, text in contexts:
            block = f"[{label}]\n{text}"
            ids = tokenizer.encode(block)
            if used + len(ids) > self.max_context_tokens:
                room = self.max_context_tokens - used
                if not blocks and room > 0:  # always keep the best one
                    blocks.append(tokenizer.decode(ids[:room]))
                break
            blocks.append(block)
            used += len(ids)
        return "\n\n".join(blocks)

    def build_messages(self, question: str, contexts: List[Context]
                       ) -> List[Dict[str, str]]:
        """Chat messages: instructions + retrieved context + question."""
        context = self._fit_context(contexts)
        user = f"Context:\n{context}\n\nQuestion: {question}"
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user}]

    def answer(self, question: str, contexts: List[Context]) -> str:
        """
            Generate an answer grounded in the given contexts.
        """

        if not contexts:
            return "No relevant source was found for this question."

        self._load()

        import torch

        messages = self.build_messages(question, contexts)
        prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,enable_thinking=False)
        inputs = self._tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            output = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)

        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)

        return THINK_RE.sub("", text).strip()
