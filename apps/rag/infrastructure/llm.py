"""LLM adapters.

The internal OpenCode HTTP server, OpenAI, YandexGPT and a local
OpenAI-compatible server are supported. All adapters implement
``ChatModelPort`` so the application layer never depends on a concrete SDK.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from apps.rag.config import Settings
from apps.rag.domain import (
    ChatMessage,
    ChatModelPort,
    LLMConfigurationError,
    LLMGeneration,
    LLMGenerationError,
)


class LangChainChatModel(ChatModelPort):
    """Adapts a ``BaseChatModel`` to the domain ``ChatModelPort``."""

    def __init__(self, inner: Any, *, provider: str, model_name: str) -> None:
        self._inner = inner
        self.provider = provider
        self.model_name = model_name

    @property
    def inner(self) -> Any:
        """The underlying LangChain model, used by the RetrievalQA adapter."""

        return self._inner

    def generate(self, messages: Sequence[ChatMessage]) -> LLMGeneration:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        message_types = {
            "system": SystemMessage,
            "user": HumanMessage,
            "assistant": AIMessage,
        }
        lc_messages = [
            message_types[message.role](content=message.content)
            for message in messages
        ]

        try:
            response = self._inner.invoke(lc_messages)
        except Exception as exc:
            raise LLMGenerationError(
                f"LLM {self.provider}/{self.model_name} call failed: {exc}"
            ) from exc

        text = self._content_to_text(getattr(response, "content", response))
        if not text.strip():
            raise LLMGenerationError("LLM returned an empty response")

        return LLMGeneration(
            text=text.strip(),
            model=self.model_name,
            usage=self._extract_usage(response),
            finish_reason=self._finish_reason(response),
        )

    @staticmethod
    def _content_to_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    value = item.get("text")
                    if isinstance(value, str):
                        parts.append(value)
            return "\n".join(parts)
        return str(content or "")

    @staticmethod
    def _extract_usage(response: Any) -> dict[str, int]:
        usage = getattr(response, "usage_metadata", None)
        if isinstance(usage, dict) and usage:
            result: dict[str, int] = {}
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                value = usage.get(key)
                if isinstance(value, int):
                    result[key] = value
            if result:
                return result

        metadata = getattr(response, "response_metadata", None) or {}
        token_usage = metadata.get("token_usage") or metadata.get("usage") or {}
        if isinstance(token_usage, dict):
            mapping = {
                "prompt_tokens": "input_tokens",
                "completion_tokens": "output_tokens",
                "total_tokens": "total_tokens",
            }
            result = {}
            for source_key, target_key in mapping.items():
                value = token_usage.get(source_key)
                if isinstance(value, int):
                    result[target_key] = value
            return result
        return {}

    @staticmethod
    def _finish_reason(response: Any) -> str | None:
        metadata = getattr(response, "response_metadata", None) or {}
        for key in ("finish_reason", "stop_reason", "finishReason"):
            value = metadata.get(key)
            if isinstance(value, str):
                return value
        return None


class StubChatModel(ChatModelPort):
    """Deterministic extractive model for smoke tests and offline demos.

    It does not call an external service. It is intentionally simple: it shows
    the CoT format and quotes the retrieved context so the whole HTTP pipeline
    can be exercised without API keys.
    """

    provider = "stub"
    model_name = "stub-extractive"

    def generate(self, messages: Sequence[ChatMessage]) -> LLMGeneration:
        user_message = next(
            (message.content for message in reversed(messages) if message.role == "user"),
            "",
        )
        question = self._between(user_message, "Вопрос:", "\n")
        context = self._extract_context(user_message)
        excerpt = context[:700].strip() or "(контекст пуст)"
        answer = (
            "Шаги:\n"
            f"1. Вопрос: {question or 'не указан'}.\n"
            "2. В промпте найден контекст из базы знаний; ниже приведён "
            "наиболее релевантный фрагмент.\n"
            "3. Ответ сформулирован только на основе этого фрагмента "
            "(режим stub не вызывает внешнюю LLM).\n\n"
            f"Ответ: {excerpt}\n\n"
            "Источники: [1]"
        )
        return LLMGeneration(text=answer, model=self.model_name, usage={})

    @staticmethod
    def _between(text: str, start: str, end: str) -> str:
        if start not in text:
            return ""
        value = text.split(start, 1)[1]
        return value.split(end, 1)[0].strip()

    @staticmethod
    def _extract_context(text: str) -> str:
        marker = "Контекст из базы:"
        if marker not in text:
            return text
        value = text.split(marker, 1)[1]
        # Drop the trailing instruction that follows the context block.
        for stop in ("\n\nСначала приведи шаги", "\n\nСначала напиши"):
            if stop in value:
                value = value.split(stop, 1)[0]
        return value.strip()


class OpenCodeChatModel(ChatModelPort):
    """Calls the internal OpenCode HTTP server (not OpenAI-compatible).

    Flow for each generation:
    1. ``POST /api/session`` with the selected model;
    2. ``POST /api/session/{id}/generate`` with the flattened chat prompt;
    3. ``DELETE /api/session/{id}`` to clean up.
    """

    provider = "opencode"

    def __init__(
        self,
        *,
        base_url: str,
        password: str,
        model_name: str,
        provider_id: str,
        agent: str | None = None,
        variant: str | None = None,
        timeout: float = 120.0,
        client: Any = None,
    ) -> None:
        import httpx

        self.model_name = model_name
        self._provider_id = provider_id
        self._agent = agent
        self._variant = variant
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/"),
            auth=("opencode", password),
            timeout=timeout,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def generate(self, messages: Sequence[ChatMessage]) -> LLMGeneration:
        prompt = self._messages_to_prompt(messages)
        session_id: str | None = None
        try:
            session_body: dict[str, Any] = {
                "title": "rag-query",
                "model": {
                    "id": self.model_name,
                    "providerID": self._provider_id,
                },
            }
            if self._agent:
                session_body["agent"] = self._agent
            if self._variant:
                session_body["model"]["variant"] = self._variant

            session_payload = self._request_json("POST", "/api/session", session_body)
            session_id = self._extract_session_id(session_payload)
            if not session_id:
                raise LLMGenerationError(
                    "OpenCode session creation returned no session id"
                )

            payload = self._request_json(
                "POST",
                f"/api/session/{session_id}/generate",
                {"prompt": prompt},
            )
            data = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(data, dict):
                raise LLMGenerationError(
                    "OpenCode generate returned an unexpected response"
                )

            text = str(data.get("text") or "").strip()
            if not text:
                raise LLMGenerationError("OpenCode returned an empty answer")

            tokens = data.get("tokens") or {}
            usage: dict[str, int] = {}
            for source_key, target_key in (
                ("input", "input_tokens"),
                ("output", "output_tokens"),
                ("reasoning", "reasoning_tokens"),
            ):
                if source_key in tokens:
                    try:
                        usage[target_key] = int(tokens.get(source_key) or 0)
                    except (TypeError, ValueError):
                        pass

            return LLMGeneration(
                text=text,
                model=self.model_name,
                usage=usage,
                finish_reason="stop",
            )
        finally:
            if session_id:
                try:
                    self._client.delete(f"/api/session/{session_id}")
                except Exception:  # noqa: BLE001 - cleanup is best-effort
                    pass

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        import httpx

        try:
            response = self._client.request(method, path, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMGenerationError(
                f"OpenCode request timed out: {method} {path}"
            ) from exc
        except httpx.RequestError as exc:
            raise LLMGenerationError(
                f"OpenCode server is unavailable: {exc}"
            ) from exc

        if response.status_code == 401:
            raise LLMConfigurationError(
                "OpenCode authentication failed; check OPENCODE_PASSWORD "
                "or OPENCODE_SERVICE_FILE"
            )
        if response.status_code >= 400:
            raise LLMGenerationError(
                f"OpenCode {method} {path} failed "
                f"({response.status_code}): {self._error_detail(response)}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMGenerationError("OpenCode returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise LLMGenerationError("OpenCode returned an unexpected JSON payload")
        return data

    @staticmethod
    def _error_detail(response: Any) -> str:
        try:
            payload = response.json()
        except ValueError:
            return response.text[:300]
        if isinstance(payload, dict):
            message = payload.get("message") or payload.get("_tag")
            if message:
                return str(message)
        return str(payload)[:300]

    @staticmethod
    def _extract_session_id(payload: Any) -> str | None:
        if not isinstance(payload, dict):
            return None
        data = payload.get("data")
        if isinstance(data, dict):
            session_id = data.get("id")
            if session_id:
                return str(session_id)
        session_id = payload.get("id")
        return str(session_id) if session_id else None

    @staticmethod
    def _messages_to_prompt(messages: Sequence[ChatMessage]) -> str:
        labels = {
            "system": "Системные инструкции",
            "user": "Сообщение пользователя",
            "assistant": "Ответ ассистента",
        }
        parts: list[str] = []
        for message in messages:
            label = labels.get(message.role, message.role)
            parts.append(f"### {label}\n{message.content.strip()}")
        return "\n\n".join(parts)


def _create_langchain_stub() -> Any:
    """Create a LangChain-compatible version of the offline stub."""

    from langchain_core.language_models.chat_models import SimpleChatModel
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    class _StubChatModel(SimpleChatModel):
        @property
        def _llm_type(self) -> str:
            return "rag-stub"

        def _call(
            self,
            messages: Sequence[Any],
            stop: Any = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> str:
            domain_messages: list[ChatMessage] = []
            for message in messages:
                if isinstance(message, SystemMessage):
                    role = "system"
                elif isinstance(message, AIMessage):
                    role = "assistant"
                elif isinstance(message, HumanMessage):
                    role = "user"
                else:
                    role = "user"
                domain_messages.append(
                    ChatMessage(role=role, content=str(message.content))
                )
            return StubChatModel().generate(domain_messages).text

    return _StubChatModel()


def create_chat_model(settings: Settings) -> ChatModelPort:
    provider = settings.llm_provider
    if provider == "stub":
        # A real LangChain Runnable is needed for RAG_ENGINE=langchain. If
        # langchain-core is absent, the plain stub still works for the direct
        # engine.
        try:
            inner = _create_langchain_stub()
        except ImportError:
            return StubChatModel()
        return LangChainChatModel(
            inner,
            provider="stub",
            model_name="stub-extractive",
        )
    if provider == "opencode":
        return _create_opencode(settings)
    if provider == "openai":
        return _create_openai(settings, local=False)
    if provider == "local":
        return _create_openai(settings, local=True)
    if provider == "yandex":
        return _create_yandex(settings)
    raise LLMConfigurationError(f"unsupported LLM provider: {provider}")


def _create_opencode(settings: Settings) -> ChatModelPort:
    password = settings.opencode_password_value
    if not password:
        raise LLMConfigurationError(
            "OpenCode password is not configured: set OPENCODE_PASSWORD "
            "or ensure the service file exists at "
            f"{settings.resolved_opencode_service_file}"
        )

    agent = (settings.opencode_agent or "").strip() or None
    variant = (settings.opencode_variant or "").strip() or None
    return OpenCodeChatModel(
        base_url=settings.opencode_base_url,
        password=password,
        model_name=settings.opencode_model,
        provider_id=settings.opencode_provider,
        agent=agent,
        variant=variant,
        timeout=settings.opencode_timeout_seconds,
    )


def _create_openai(settings: Settings, *, local: bool) -> ChatModelPort:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise LLMConfigurationError(
            "langchain-openai is not installed; run pip install -r requirements.txt"
        ) from exc

    if local:
        api_key = settings.local_llm_api_key_value
        base_url = settings.local_llm_base_url
        model_name = settings.local_llm_model
        provider = "local"
    else:
        api_key = settings.openai_api_key_value
        if not api_key:
            raise LLMConfigurationError(
                "OPENAI_API_KEY is not set; choose LLM_PROVIDER=local, "
                "LLM_PROVIDER=yandex or LLM_PROVIDER=stub for offline runs"
            )
        base_url = settings.openai_base_url
        model_name = settings.llm_model
        provider = "openai"

    try:
        inner = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    except Exception as exc:
        raise LLMConfigurationError(
            f"cannot initialize OpenAI-compatible model {model_name!r}: {exc}"
        ) from exc

    return LangChainChatModel(inner, provider=provider, model_name=model_name)


def _create_yandex(settings: Settings) -> ChatModelPort:
    try:
        from langchain_community.chat_models import ChatYandexGPT
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise LLMConfigurationError(
            "YandexGPT support requires langchain-community and yandexcloud; "
            "install them with pip install langchain-community yandexcloud"
        ) from exc

    api_key = settings.yandex_api_key_value
    iam_token = settings.yandex_iam_token_value
    if not api_key and not iam_token:
        raise LLMConfigurationError(
            "set YANDEX_API_KEY or YANDEX_IAM_TOKEN for LLM_PROVIDER=yandex"
        )
    if not settings.yandex_folder_id and not settings.yandex_model_uri:
        raise LLMConfigurationError(
            "set YANDEX_FOLDER_ID or YANDEX_MODEL_URI for LLM_PROVIDER=yandex"
        )

    kwargs: dict[str, Any] = {
        "model_name": settings.yandex_model_name,
        "model_version": settings.yandex_model_version,
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
    }
    if settings.yandex_folder_id:
        kwargs["folder_id"] = settings.yandex_folder_id
    if settings.yandex_model_uri:
        kwargs["model_uri"] = settings.yandex_model_uri
    if api_key:
        kwargs["api_key"] = api_key
    else:
        kwargs["iam_token"] = iam_token

    try:
        inner = ChatYandexGPT(**kwargs)
    except Exception as exc:
        raise LLMConfigurationError(
            f"cannot initialize YandexGPT: {exc}"
        ) from exc

    return LangChainChatModel(
        inner,
        provider="yandex",
        model_name=settings.yandex_model_name,
    )
