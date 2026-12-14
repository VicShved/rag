from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from apps.rag.config import Settings
from apps.rag.domain import (
    ChatMessage,
    LLMConfigurationError,
    LLMGenerationError,
)
from apps.rag.infrastructure.llm import (
    OpenCodeChatModel,
    create_chat_model,
)


def test_opencode_generate_http_flow() -> None:
    calls: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        calls.append((request.method, request.url.path, body))
        if request.method == "POST" and request.url.path == "/api/session":
            assert body is not None
            assert body["title"] == "rag-query"
            assert body["model"] == {
                "id": "deepseek-v4.1-flash",
                "providerID": "opencode-go",
            }
            return httpx.Response(200, json={"data": {"id": "ses_test"}})
        if (
            request.method == "POST"
            and request.url.path == "/api/session/ses_test/generate"
        ):
            assert body is not None
            assert "### Системные инструкции" in body["prompt"]
            assert "### Сообщение пользователя" in body["prompt"]
            return httpx.Response(
                200,
                json={
                    "data": {
                        "text": "Ответ: ок",
                        "tokens": {
                            "input": 100,
                            "output": 5,
                            "reasoning": 2,
                        },
                        "cost": 0,
                    }
                },
            )
        if (
            request.method == "DELETE"
            and request.url.path == "/api/session/ses_test"
        ):
            return httpx.Response(204)
        return httpx.Response(404)

    client = httpx.Client(
        base_url="http://opencode.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        model = OpenCodeChatModel(
            base_url="http://opencode.test",
            password="secret",
            model_name="deepseek-v4.1-flash",
            provider_id="opencode-go",
            client=client,
        )
        result = model.generate(
            [
                ChatMessage(role="system", content="Система"),
                ChatMessage(role="user", content="Вопрос"),
            ]
        )
    finally:
        client.close()

    assert result.text == "Ответ: ок"
    assert result.model == "deepseek-v4.1-flash"
    assert result.usage == {
        "input_tokens": 100,
        "output_tokens": 5,
        "reasoning_tokens": 2,
    }
    assert calls[-1][0] == "DELETE"


def test_opencode_http_errors_are_mapped() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/session":
            return httpx.Response(
                500,
                json={"message": "session failed"},
            )
        return httpx.Response(404)

    client = httpx.Client(
        base_url="http://opencode.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        model = OpenCodeChatModel(
            base_url="http://opencode.test",
            password="secret",
            model_name="deepseek-v4.1-flash",
            provider_id="opencode-go",
            client=client,
        )
        with pytest.raises(LLMGenerationError, match="session failed"):
            model.generate([ChatMessage(role="user", content="q")])
    finally:
        client.close()


def test_opencode_unauthorized_is_configuration_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"message": "Authentication required"})

    client = httpx.Client(
        base_url="http://opencode.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        model = OpenCodeChatModel(
            base_url="http://opencode.test",
            password="wrong",
            model_name="deepseek-v4.1-flash",
            provider_id="opencode-go",
            client=client,
        )
        with pytest.raises(LLMConfigurationError, match="authentication failed"):
            model.generate([ChatMessage(role="user", content="q")])
    finally:
        client.close()


def test_opencode_password_reads_service_file(tmp_path: Path) -> None:
    service_file = tmp_path / "service.json"
    service_file.write_text('{"password": "file-secret"}', encoding="utf-8")

    settings = Settings(opencode_service_file=service_file)
    assert settings.opencode_password_value == "file-secret"

    override = Settings(
        opencode_service_file=tmp_path / "missing.json",
        opencode_password="env-secret",
    )
    assert override.opencode_password_value == "env-secret"


def test_factory_creates_opencode_model() -> None:
    settings = Settings(
        llm_provider="opencode",
        opencode_password="secret",
        opencode_base_url="http://opencode.test",
        opencode_model="deepseek-v4.1-flash",
        opencode_provider="opencode-go",
    )
    model = create_chat_model(settings)
    try:
        assert isinstance(model, OpenCodeChatModel)
        assert model.provider == "opencode"
        assert model.model_name == "deepseek-v4.1-flash"
    finally:
        if hasattr(model, "close"):
            model.close()
