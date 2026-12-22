#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Qwen LLM service implementation using Bailian's Chat Completions API."""

import inspect
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from loguru import logger
from openai.types.chat import ChatCompletionChunk

from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.adapters.llm.services.qwen_adapter import QwenLLMAdapter
from pipecat.frames.frames import (
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

_CHAT_BASE_URL = "https://{workspace_id}.{region}.maas.aliyuncs.com/compatible-mode/v1"


@dataclass
class QwenLLMSettings(BaseOpenAILLMService.Settings):
    """Settings for QwenLLMService.

    Parameters:
        enable_thinking: Whether the model thinks before it answers. Off by
            default, so the model answers immediately. A model that refuses to
            disable thinking needs this set to ``True``. An
            ``extra_body.enable_thinking`` value wins over this setting. When
            thinking is on, the thought is sent back on the next turn and
            billed as input tokens.
        enable_search: Whether the model may search the web before answering.
            Off by default. When on, Bailian decides whether a query needs
            search. Search adds latency and input tokens.
    """

    enable_thinking: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    enable_search: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class QwenLLMService(OpenAILLMService):
    """A service for interacting with Alibaba Cloud's Qwen LLM API.

    Uses Bailian's OpenAI-compatible Chat Completions endpoint. The host is
    ``https://{workspace_id}.{region}.maas.aliyuncs.com/compatible-mode/v1``.
    The API key must belong to the same region. When ``base_url`` is set, that
    URL is used instead; ``workspace_id`` is still required.

    Thinking is off unless the request enables it. When it is on, the
    model's thought is sent back on the assistant message of the next turn,
    where it is billed as input tokens.

    Web search is off unless ``enable_search`` is set. When it is on, the model
    may search the web before answering. Search adds latency and input tokens.
    """

    # Qwen doesn't support the "developer" message role.
    # This value is used by BaseOpenAILLMService when calling the adapter.
    supports_developer_role = False

    # Copies a stored thought onto the next assistant message as reasoning_content.
    adapter_class = QwenLLMAdapter

    Settings = QwenLLMSettings
    _settings: Settings
    _requires_api_key = True

    def __init__(
        self,
        *,
        api_key: str,
        workspace_id: str,
        region: Literal[
            "cn-beijing",
            "ap-southeast-1",
            "us-east-1",
            "eu-central-1",
            "ap-northeast-1",
            "cn-hongkong",
        ] = "cn-beijing",
        base_url: str | None = None,
        model: str | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Qwen LLM service.

        Args:
            api_key: The API key for accessing Qwen's API (DashScope API key).
                The key must belong to ``region``.
            workspace_id: Bailian workspace ID, used as the endpoint's
                subdomain. Required even when ``base_url`` is set.
            region: Bailian region for the workspace host. Defaults to
                ``cn-beijing``. Allowed values are ``cn-beijing``,
                ``ap-southeast-1``, ``us-east-1``, ``eu-central-1``,
                ``ap-northeast-1``, and ``cn-hongkong``.
            base_url: Complete API base URL. When set, used instead of the
                host built from ``workspace_id`` and ``region``.
            model: The model identifier to use. Defaults to "qwen-plus".

                .. deprecated:: 0.0.105
                    Use ``settings=QwenLLMService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            **kwargs: Additional keyword arguments passed to OpenAILLMService.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model="qwen-plus",
            enable_thinking=False,
            enable_search=False,
        )

        # 2. Apply direct init arg overrides (deprecated)
        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model

        # 3. (No step 3, as there's no params object to apply)

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        if base_url is None:
            base_url = _CHAT_BASE_URL.format(workspace_id=workspace_id, region=region)

        super().__init__(api_key=api_key, base_url=base_url, settings=default_settings, **kwargs)
        logger.info(f"Initialized Qwen LLM service with model: {self._settings.model}")

    def create_client(self, api_key=None, base_url=None, **kwargs):
        """Create OpenAI-compatible client for Qwen API endpoint.

        Args:
            api_key: API key for authentication. If None, uses instance default.
            base_url: Base URL for the API. If None, uses instance default.
            **kwargs: Additional arguments passed to the parent client creation.

        Returns:
            An OpenAI-compatible client configured for Qwen's API.
        """
        logger.debug(f"Creating Qwen client with base URL: {base_url}")
        return super().create_client(api_key, base_url, **kwargs)

    def build_chat_completion_params(self, params_from_context: OpenAILLMInvocationParams) -> dict:
        """Build parameters for a Qwen chat completion request.

        ``enable_thinking`` travels in ``extra_body``. When that body already
        sets it, that value is the one sent, and ``preserve_thinking`` is added
        as true only when the value is true and the body did not set
        ``preserve_thinking``. When the setting ``enable_thinking`` is true and
        the body did not set it, the request sends ``enable_thinking`` true and
        ``preserve_thinking`` true, unless the body already set
        ``preserve_thinking``. Otherwise the request sends the low-latency
        default, ``enable_thinking`` false with no ``preserve_thinking``.
        ``use_provider_thinking_default`` skips that default, so neither field
        is added and the model runs at Qwen's own thinking default. Other keys
        already in ``extra_body`` stay as the caller set them, including an
        explicit ``preserve_thinking``.

        ``enable_search`` also travels in ``extra_body``. The request always
        sends the stored value, true or false. A value already in
        ``extra_body`` wins over ``Settings.enable_search``.

        Args:
            params_from_context: Parameters, derived from the LLM context, to
                use for the chat completion. Contains messages, tools, and tool
                choice.

        Returns:
            Dictionary of parameters for the chat completion request.
        """
        params = super().build_chat_completion_params(params_from_context)
        extra_body = params.get("extra_body")
        if isinstance(extra_body, Mapping) and "enable_thinking" in extra_body:
            if extra_body.get("enable_thinking") is True and "preserve_thinking" not in extra_body:
                params["extra_body"] = {**extra_body, "preserve_thinking": True}
        elif self._settings.enable_thinking is True:
            self._merge_extra_body(params, {"enable_thinking": True, "preserve_thinking": True})
        else:
            self._apply_thinking_default(
                params,
                assert_given(self._settings.model) or "",
                {"extra_body": {"enable_thinking": False}},
                can_think=True,
                provider="Qwen",
                settings_fields="`enable_thinking`",
            )
        self._merge_extra_body(params, {"enable_search": self._settings.enable_search})
        return params

    def _thinking_enabled(self) -> bool:
        """Whether this request asks the model to think.

        ``extra_body.enable_thinking`` wins when it is present. Otherwise
        ``Settings.enable_thinking`` decides. When that setting is not true
        and ``use_provider_thinking_default`` is true, the request omits the
        field and the model may think.
        """
        extra_body = self._settings.extra.get("extra_body")
        if isinstance(extra_body, Mapping) and "enable_thinking" in extra_body:
            return extra_body.get("enable_thinking") is True
        if self._settings.enable_thinking is True:
            return True
        return assert_given(self._settings.use_provider_thinking_default)

    async def get_chat_completions(self, context: LLMContext) -> AsyncIterator[ChatCompletionChunk]:
        """Return the chat completion stream.

        With thinking off, the parent stream is returned unchanged; the parent
        loop speaks ``delta.content`` and reasoning text is ignored. With
        thinking on, ``reasoning_content`` is pushed as thought frames before
        that loop runs. Thinking is on when the request's effective
        ``enable_thinking`` is true, including an ``extra_body`` override,
        and when the request leaves thinking at Qwen's default.

        Args:
            context: The LLM context for the completion request.

        Returns:
            The chat completion stream.
        """
        stream = await super().get_chat_completions(context)
        if not self._thinking_enabled():
            return stream
        return self._handle_reasoning_content(stream)

    async def _handle_reasoning_content(
        self, stream: AsyncIterator[ChatCompletionChunk]
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Push ``reasoning_content`` as thought frames and close the inner stream.

        A thought starts at the first reasoning delta and ends when spoken
        content or tool calls begin, or when the stream ends with the thought
        still open. ``reasoning_content`` is read from the delta, and from
        ``model_extra`` when that attribute is empty. The parent closes this
        wrapper, not the OpenAI stream, so the inner stream is closed here.

        Args:
            stream: The chat completion stream from the parent service.

        Yields:
            The same chunks. Spoken ``content`` is left for the parent loop.
        """
        thought_open = False
        llm_id = self.get_llm_adapter().id_for_llm_specific_messages
        try:
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta:
                    delta = chunk.choices[0].delta
                    reasoning = _reasoning_content(delta)
                    if reasoning:
                        if not thought_open:
                            thought_open = True
                            await self.push_frame(
                                LLMThoughtStartFrame(append_to_context=True, llm=llm_id)
                            )
                        await self.push_frame(LLMThoughtTextFrame(text=reasoning))
                    if thought_open and (
                        getattr(delta, "content", None) or getattr(delta, "tool_calls", None)
                    ):
                        await self.push_frame(LLMThoughtEndFrame())
                        thought_open = False
                yield chunk
        finally:
            try:
                if thought_open:
                    await self.push_frame(LLMThoughtEndFrame())
            finally:
                await self._close_inner_stream(stream)

    async def _close_inner_stream(self, stream: AsyncIterator[ChatCompletionChunk]) -> None:
        """Close the OpenAI stream this wrapper owns.

        The parent closes the wrapper, so the underlying stream is released
        here, including when the response is cancelled early.

        Args:
            stream: The chat completion stream returned by the parent service.
        """
        close = getattr(stream, "close", None)
        if close is None:
            return
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.exception(
                "QwenLLMService: error while closing underlying chat completion stream"
            )


def _reasoning_content(delta: Any) -> str | None:
    """Return reasoning text from the delta, or from ``model_extra`` when empty.

    Args:
        delta: A streaming chat-completion delta.

    Returns:
        The reasoning text, or None when the delta has none.
    """
    text = getattr(delta, "reasoning_content", None)
    if not text:
        extra = getattr(delta, "model_extra", None)
        if isinstance(extra, Mapping):
            text = extra.get("reasoning_content")
    if isinstance(text, str) and text:
        return text
    return None
