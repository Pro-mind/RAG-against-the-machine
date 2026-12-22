
"""Generate answers from retrieved passages using Qwen3-0.6B."""

import re
from typing import Any, List, NamedTuple, Optional, Protocol, Sequence

from .config import (
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_MAX_CONTEXT_PASSAGES,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MODEL,
    NO_CONTEXT_ANSWER,
)
from .models import MinimalSource


SYSTEM_PROMPT = """You answer questions about the vLLM codebase.

Rules:
- Use only the provided context. Do not invent information.
- Answer directly in at most five sentences.
- Mention the source file for each important fact.
- If the context does not contain the answer, say so.
"""

THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)


class GenerationError(RuntimeError):
    """Raised when text generation fails."""


class ModelLoadError(GenerationError):
    """Raised when the language model cannot be loaded."""


class Passage(NamedTuple):
    source: MinimalSource
    text: str


class TextGenerator(Protocol):
    def generate(self, system: str, user: str, max_new_tokens: int) -> str:
        ...


class QwenGenerator:
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model_name = model_name
        self.tokenizer: Any = None
        self.model: Any = None

    def load(self) -> None:
        if self.model is not None:
            return

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
            self.model.eval()
        except Exception as exc:
            raise ModelLoadError(f"Cannot load model: {exc}") from exc

    def generate(self, system: str, user: str, max_new_tokens: int) -> str:
        self.load()

        try:
            import torch

            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]

            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

            inputs = self.tokenizer(prompt, return_tensors="pt")
            with torch.inference_mode():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            new_tokens = output[0][inputs["input_ids"].shape[1]:]
            return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

        except Exception as exc:
            raise GenerationError(f"Generation failed: {exc}") from exc


def clean_output(text: str) -> str:
    text = THINK_PATTERN.sub("", text)

    if "<think>" in text:
        text = text.split("<think>", 1)[0]

    return text.replace("</think>", "").strip()


def select_passages(
    passages: Sequence[Passage],
    max_chars: int,
    max_passages: int,
) -> List[Passage]:
    selected = []
    remaining = max_chars

    for passage in passages:
        if len(selected) >= max_passages or remaining <= 0:
            break

        if not passage.text.strip():
            continue

        text = passage.text[:remaining]
        selected.append(Passage(passage.source, text))
        remaining -= len(text)

    return selected


def build_user_prompt(question: str, passages: Sequence[Passage]) -> str:
    context = "\n\n".join(
        f"[{i}] {p.source.file_path}\n{p.text.strip()}"
        for i, p in enumerate(passages, 1)
    )

    return (
        f"Context:\n{context}\n\n"
        f"Question: {question.strip()}\n"
        "Answer:"
    )


class AnswerGenerator:
    def __init__(
        self,
        backend: Optional[TextGenerator] = None,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        max_passages: int = DEFAULT_MAX_CONTEXT_PASSAGES,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        model_name: str = DEFAULT_MODEL,
    ) -> None:
        if min(max_context_chars, max_passages, max_new_tokens) <= 0:
            raise ValueError("Generation limits must be positive")

        self.backend = backend if backend is not None else QwenGenerator(model_name)
        self.max_context_chars = max_context_chars
        self.max_passages = max_passages
        self.max_new_tokens = max_new_tokens

    def answer(self, question: str, passages: Sequence[Passage]) -> str:
        selected = select_passages(
            passages, self.max_context_chars, self.max_passages
        )

        if not selected:
            return NO_CONTEXT_ANSWER

        prompt = build_user_prompt(question, selected)
        reply = self.backend.generate(
            SYSTEM_PROMPT, prompt, self.max_new_tokens
        )

        return clean_output(reply) or NO_CONTEXT_ANSWER
