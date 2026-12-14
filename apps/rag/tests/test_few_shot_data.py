from __future__ import annotations

import json
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXAMPLES_PATH = SERVICE_ROOT / "data" / "few_shot_examples.json"


def load_examples() -> list[dict]:
    return json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))


def test_examples_are_grounded_in_real_documents() -> None:
    examples = load_examples()
    assert len(examples) >= 2

    for example in examples:
        source = PROJECT_ROOT / example["source_path"]
        assert source.is_file(), f"source is missing: {source}"

        text = source.read_text(encoding="utf-8")
        assert example["evidence"] in text, (
            f"evidence for {example['id']} is not present in {source}"
        )


def test_examples_are_well_formed_few_shot_answers() -> None:
    examples = load_examples()
    ids = {example["id"] for example in examples}
    assert len(ids) == len(examples)

    for example in examples:
        assert example["question"].strip()
        assert example["source_path"].startswith("knowledge_base/")
        assert "Шаги:" in example["answer"]
        assert "Ответ:" in example["answer"]
        assert "Источники:" in example["answer"]
