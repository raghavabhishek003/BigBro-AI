"""Unit tests for src/generation/generator.py using mocked Gemini clients."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.generation.generator import (
    DEFAULT_MODEL,
    SYSTEM_INSTRUCTION,
    ConfigurationError,
    GenerationError,
    Generator,
)
from src.retrieval.retriever import RetrievedChunk


class FakeModels:
    """Mock for client.models that records calls and returns fake responses."""

    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: Any = None,
    ) -> Any:
        self.calls.append(
            {"model": model, "contents": contents, "config": config}
        )
        if self.error is not None:
            raise self.error
        return self.response


class FakeGeminiClient:
    """Minimal stand-in matching google.genai.Client.models."""

    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.models = FakeModels(response=response, error=error)


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            id="ml_notes.pdf:page_2:chunk_0",
            text="RAG combines document retrieval with an LLM to ground answers.",
            source="ml_notes.pdf",
            page_number=2,
            chunk_index=0,
            distance=0.14,
        ),
        RetrievedChunk(
            id="ml_notes.pdf:page_5:chunk_1",
            text="ChromaDB persists vector embeddings locally.",
            source="ml_notes.pdf",
            page_number=5,
            chunk_index=1,
            distance=0.25,
        ),
    ]


def test_successful_answer_generation_and_prompt_contents() -> None:
    fake_client = FakeGeminiClient(
        response=SimpleNamespace(
            text="  RAG pairs retrieval with an LLM (Source: ml_notes.pdf, Page 2).  "
        )
    )
    generator = Generator(model_name="gemini-2.5-flash", client=fake_client)

    answer = generator.generate_answer(
        question="  What is RAG?  ",
        retrieved_chunks=_sample_chunks(),
    )

    assert answer == "RAG pairs retrieval with an LLM (Source: ml_notes.pdf, Page 2)."
    assert len(fake_client.models.calls) == 1

    call = fake_client.models.calls[0]
    assert call["model"] == "gemini-2.5-flash"
    prompt = call["contents"]
    assert "What is RAG?" in prompt
    assert "RAG combines document retrieval with an LLM to ground answers." in prompt
    assert "ChromaDB persists vector embeddings locally." in prompt
    assert "Source: ml_notes.pdf | Page: 2 | Chunk: 0" in prompt
    assert "Source: ml_notes.pdf | Page: 5 | Chunk: 1" in prompt
    assert "source filenames and page numbers" in prompt.lower()
    assert "not in the uploaded documents" in prompt.lower()
    assert call["config"].system_instruction == SYSTEM_INSTRUCTION


def test_chat_history_included_in_prompt_and_capped() -> None:
    fake_client = FakeGeminiClient(response=SimpleNamespace(text="Follow-up answer."))
    generator = Generator(client=fake_client)

    history = [
        {"role": "user", "content": f"Message {i}"}
        for i in range(8)
    ] + [
        {"role": "assistant", "content": "Latest reply"},
        {"role": "user", "content": "   "},  # blank entry should be skipped
    ]

    answer = generator.generate_answer(
        question="Can you explain that further?",
        retrieved_chunks=_sample_chunks(),
        chat_history=history,
    )

    assert answer == "Follow-up answer."
    prompt = fake_client.models.calls[0]["contents"]
    assert "## Conversation History" in prompt
    assert "Latest reply" in prompt
    # Older turns beyond MAX_HISTORY_MESSAGES (6) are omitted.
    assert "Message 0" not in prompt
    assert "Message 7" in prompt


def test_empty_retrieved_context_notes_no_context() -> None:
    fake_client = FakeGeminiClient(
        response=SimpleNamespace(
            text="That information is not available in the uploaded documents."
        )
    )
    generator = Generator(client=fake_client)

    answer = generator.generate_answer(
        question="What is the exam date?",
        retrieved_chunks=[],
    )

    assert "not available in the uploaded documents" in answer
    prompt = fake_client.models.calls[0]["contents"]
    assert "No relevant PDF context was retrieved" in prompt
    assert "What is the exam date?" in prompt


@pytest.mark.parametrize("bad_question", ["", "   ", "\n\t"])
def test_empty_question_raises_value_error(bad_question: str) -> None:
    fake_client = FakeGeminiClient(response=SimpleNamespace(text="unused"))
    generator = Generator(client=fake_client)

    with pytest.raises(ValueError, match="empty"):
        generator.generate_answer(bad_question, _sample_chunks())

    assert fake_client.models.calls == []


@pytest.mark.parametrize("bad_question", [None, 42, ["question"], {"q": "hi"}])
def test_invalid_question_type_raises_value_error(bad_question: object) -> None:
    fake_client = FakeGeminiClient(response=SimpleNamespace(text="unused"))
    generator = Generator(client=fake_client)

    with pytest.raises(ValueError, match="string"):
        generator.generate_answer(bad_question, _sample_chunks())  # type: ignore[arg-type]

    assert fake_client.models.calls == []


def test_invalid_chunks_and_history_types_raise_value_error() -> None:
    generator = Generator(client=FakeGeminiClient(response=SimpleNamespace(text="ok")))

    with pytest.raises(ValueError, match="retrieved_chunks must be a list"):
        generator.generate_answer("Valid?", "not a list")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="chat_history must be a list or None"):
        generator.generate_answer("Valid?", [], chat_history="bad")  # type: ignore[arg-type]


def test_api_failure_raises_chained_generation_error() -> None:
    root_error = RuntimeError("Simulated Gemini API failure")
    fake_client = FakeGeminiClient(error=root_error)
    generator = Generator(client=fake_client)

    with pytest.raises(GenerationError, match="Failed to generate answer") as exc_info:
        generator.generate_answer("What is RAG?", _sample_chunks())

    assert exc_info.value.__cause__ is root_error


@pytest.mark.parametrize(
    "bad_response",
    [
        None,
        SimpleNamespace(text=None),
        SimpleNamespace(text=""),
        SimpleNamespace(text="   "),
        SimpleNamespace(text=123),
    ],
)
def test_invalid_or_empty_model_response_raises_generation_error(
    bad_response: Any,
) -> None:
    fake_client = FakeGeminiClient(response=bad_response)
    generator = Generator(client=fake_client)

    with pytest.raises(GenerationError, match="empty or invalid response"):
        generator.generate_answer("What is RAG?", _sample_chunks())


def test_missing_api_key_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.generation.generator.load_dotenv", lambda **_kw: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        Generator()


def test_model_name_defaults_and_reads_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    default_gen = Generator(client=FakeGeminiClient())
    assert default_gen.model_name == DEFAULT_MODEL

    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
    env_gen = Generator(client=FakeGeminiClient())
    assert env_gen.model_name == "gemini-2.5-pro"
