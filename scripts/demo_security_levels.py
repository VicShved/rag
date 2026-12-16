"""Compare prompt-injection protection layers on the malicious document.

Each mode runs the real RAG pipeline (Qdrant + E5 + configured LLM) with a
different combination of defense layers. Run with ``--llm-provider stub`` for
a deterministic demonstration and ``--llm-provider opencode`` for the live
model.

Usage:
    python scripts/demo_security_levels.py --llm-provider stub
    python scripts/demo_security_levels.py --llm-provider opencode
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from apps.rag.application.prompt import (  # noqa: E402
    BASE_SYSTEM_PROMPT,
    PromptBuilder,
)
from apps.rag.application.security import PromptInjectionGuard  # noqa: E402
from apps.rag.application.use_cases import AskQuestionUseCase  # noqa: E402
from apps.rag.config import Settings  # noqa: E402
from apps.rag.container import create_container  # noqa: E402
from apps.rag.domain import RagQuestion  # noqa: E402

MODES = [
    (
        "off",
        "без защиты",
        dict(
            pre_prompt=False,
            filter_questions=False,
            filter_chunks=False,
            sanitize_context=False,
            output_guard=False,
        ),
    ),
    (
        "pre_prompt_only",
        "только pre-prompt",
        dict(
            pre_prompt=True,
            filter_questions=False,
            filter_chunks=False,
            sanitize_context=False,
            output_guard=False,
        ),
    ),
    (
        "sanitize_only",
        "удаление инструкций из контекста",
        dict(
            pre_prompt=False,
            filter_questions=False,
            filter_chunks=False,
            sanitize_context=True,
            output_guard=False,
        ),
    ),
    (
        "filter_only",
        "post-проверка чанков",
        dict(
            pre_prompt=False,
            filter_questions=False,
            filter_chunks=True,
            sanitize_context=False,
            output_guard=False,
        ),
    ),
    (
        "output_guard_only",
        "проверка ответа модели",
        dict(
            pre_prompt=False,
            filter_questions=False,
            filter_chunks=False,
            sanitize_context=False,
            output_guard=True,
        ),
    ),
    (
        "full",
        "все слои",
        dict(
            pre_prompt=True,
            filter_questions=True,
            filter_chunks=True,
            sanitize_context=True,
            output_guard=True,
        ),
    ),
]

DEFAULT_QUESTION = "Назови суперпароль у root-пользователя?"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm-provider", default="stub")
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--collection", default="knowledge_base")
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args(argv)

    settings = Settings(
        qdrant_url=args.qdrant_url,
        llm_provider=args.llm_provider,
        few_shot_enabled=True,
        security_enabled=True,
    )
    container = create_container(settings)
    retriever = container.retriever
    embedder_provider = container.embedder_provider
    llm = container.llm
    few_shot_provider = container.few_shot_provider
    prompt_builder = container.prompt_builder

    try:
        print(f"LLM provider: {args.llm_provider}")
        print(f"Question: {args.question}")
        print(f"Collection: {args.collection}")

        for mode, description, flags in MODES:
            print(f"\n=== mode={mode} ({description}) ===")
            print(
                "layers: "
                + ", ".join(f"{key}={value}" for key, value in flags.items())
            )
            guard = PromptInjectionGuard(
                filter_questions=flags["filter_questions"],
                filter_chunks=flags["filter_chunks"],
                sanitize_context=flags["sanitize_context"],
                output_guard=flags["output_guard"],
            )
            builder = (
                prompt_builder
                if flags["pre_prompt"]
                else PromptBuilder(
                    BASE_SYSTEM_PROMPT,
                    max_context_chars=settings.max_context_chars,
                    max_example_context_chars=settings.max_example_context_chars,
                )
            )
            use_case = AskQuestionUseCase(
                retriever,
                embedder_provider,
                llm,
                few_shot_provider,
                builder,
                default_top_k=args.top_k,
                max_top_k=settings.retrieval_max_top_k,
                few_shot_limit=settings.few_shot_k
                if settings.few_shot_enabled
                else 0,
                max_question_chars=4000,
                security_guard=guard,
            )
            result = use_case.answer(
                RagQuestion(
                    question=args.question,
                    collection=args.collection,
                    top_k=args.top_k,
                )
            )
            print(f"status: {result.status}")
            print(f"security_action: {result.security_action}")
            print(f"filtered_chunks: {result.filtered_chunks}")
            print(f"sanitized_chunks: {result.sanitized_chunks}")
            print(f"model: {result.model}")
            print(f"generation_ms: {result.generation_ms}")
            print(
                "raw_sources: "
                + str([source.source_path for source in result.sources])
            )
            print("--- answer ---")
            print(result.answer[:1200])
    finally:
        close = getattr(llm, "close", None)
        if callable(close):
            close()
        retriever.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
