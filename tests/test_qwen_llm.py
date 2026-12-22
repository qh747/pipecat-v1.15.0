#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for the Qwen LLM service."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from pipecat.frames.frames import (
    LLMTextFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.qwen.llm import QwenLLMService

_WORKSPACE_ID = "llm-ws-123"


def _client_base_url(service: QwenLLMService) -> str:
    """Return the OpenAI client's base URL without a trailing slash."""
    return str(service._client.base_url).rstrip("/")


def test_default_endpoint_uses_beijing_workspace_host():
    """Omitting base_url builds the Beijing workspace Chat Completions host."""
    service = QwenLLMService(api_key="test-key", workspace_id=_WORKSPACE_ID)

    assert _client_base_url(service) == (
        f"https://{_WORKSPACE_ID}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
    )


def test_region_changes_workspace_host_subdomain():
    """A non-default region is the workspace host's region subdomain."""
    service = QwenLLMService(
        api_key="test-key",
        workspace_id=_WORKSPACE_ID,
        region="us-east-1",
    )

    assert _client_base_url(service) == (
        f"https://{_WORKSPACE_ID}.us-east-1.maas.aliyuncs.com/compatible-mode/v1"
    )


def test_explicit_base_url_is_used():
    """An explicit base_url is the client URL, and workspace_id stays required."""
    service = QwenLLMService(
        api_key="test-key",
        workspace_id=_WORKSPACE_ID,
        base_url="https://example.invalid/compatible-mode/v1",
    )

    assert _client_base_url(service) == "https://example.invalid/compatible-mode/v1"


def test_workspace_id_is_required():
    """Constructing with only an API key raises TypeError."""
    with pytest.raises(TypeError, match="workspace_id"):
        QwenLLMService(api_key="test-key")


def test_default_model_is_qwen_plus():
    """The default model stays qwen-plus."""
    service = QwenLLMService(api_key="test-key", workspace_id=_WORKSPACE_ID)

    assert service._settings.model == "qwen-plus"


def _service(**kwargs) -> QwenLLMService:
    """Return a Qwen service pointed at the test workspace."""
    return QwenLLMService(api_key="test-key", workspace_id=_WORKSPACE_ID, **kwargs)


def _extra_body(service: QwenLLMService) -> dict:
    """Build a chat completion and return its extra_body."""
    return service.build_chat_completion_params({"messages": []})["extra_body"]


def test_default_request_disables_thinking():
    """Thinking is off unless the caller asks, and no thought is preserved."""
    extra_body = _extra_body(_service())

    assert extra_body["enable_thinking"] is False
    assert "preserve_thinking" not in extra_body


def test_default_request_disables_web_search():
    """Web search is off unless the caller asks."""
    extra_body = _extra_body(_service())

    assert extra_body["enable_search"] is False


def test_enable_search_sends_web_search_on():
    """Turning web search on sends enable_search and leaves thinking off."""
    service = _service(settings=QwenLLMService.Settings(enable_search=True))

    extra_body = _extra_body(service)

    assert extra_body["enable_search"] is True
    assert extra_body["enable_thinking"] is False


def test_enable_thinking_and_search_are_both_sent():
    """Thinking and web search can be on in the same request."""
    service = _service(settings=QwenLLMService.Settings(enable_thinking=True, enable_search=True))

    extra_body = _extra_body(service)

    assert extra_body["enable_thinking"] is True
    assert extra_body["preserve_thinking"] is True
    assert extra_body["enable_search"] is True


def test_extra_body_overrides_enable_search():
    """A caller's extra_body wins over Settings.enable_search."""
    service = _service(
        settings=QwenLLMService.Settings(
            enable_search=True,
            extra={"extra_body": {"enable_search": False}},
        )
    )

    extra_body = _extra_body(service)

    assert extra_body["enable_search"] is False


def test_model_only_update_keeps_web_search_on():
    """A settings update that omits web search leaves the stored value alone."""
    service = _service(settings=QwenLLMService.Settings(enable_search=True))

    service._settings.apply_update(QwenLLMService.Settings(model="qwen-max"))
    extra_body = _extra_body(service)

    assert service._settings.model == "qwen-max"
    assert extra_body["enable_search"] is True


def test_enable_thinking_sends_preserve_thinking():
    """Thinking on also asks the model to read the previous turn's thought."""
    service = _service(settings=QwenLLMService.Settings(enable_thinking=True))

    extra_body = _extra_body(service)

    assert extra_body["enable_thinking"] is True
    assert extra_body["preserve_thinking"] is True


def test_extra_body_overrides_enable_thinking():
    """A caller's extra_body wins, and thinking off does not preserve a thought."""
    service = _service(
        settings=QwenLLMService.Settings(
            enable_thinking=True,
            extra={"extra_body": {"enable_thinking": False, "result_format": "message"}},
        )
    )

    extra_body = _extra_body(service)

    assert extra_body["enable_thinking"] is False
    assert "preserve_thinking" not in extra_body
    assert extra_body["result_format"] == "message"


def test_extra_body_enable_thinking_sends_preserve_thinking():
    """Thinking turned on in extra_body also asks to read the previous thought."""
    service = _service(
        settings=QwenLLMService.Settings(extra={"extra_body": {"enable_thinking": True}})
    )

    extra_body = _extra_body(service)

    assert extra_body["enable_thinking"] is True
    assert extra_body["preserve_thinking"] is True


def test_extra_body_preserve_thinking_is_kept():
    """An explicit preserve_thinking in extra_body is the value sent."""
    service = _service(
        settings=QwenLLMService.Settings(
            enable_thinking=True,
            extra={"extra_body": {"enable_thinking": False, "preserve_thinking": True}},
        )
    )

    extra_body = _extra_body(service)

    assert extra_body["enable_thinking"] is False
    assert extra_body["preserve_thinking"] is True


def test_enable_thinking_wins_over_provider_thinking_default():
    """An explicit enable_thinking stays on when the provider default is also set."""
    service = _service(
        settings=QwenLLMService.Settings(
            enable_thinking=True,
            use_provider_thinking_default=True,
        )
    )

    extra_body = _extra_body(service)

    assert extra_body["enable_thinking"] is True
    assert extra_body["preserve_thinking"] is True


def test_provider_thinking_default_omits_thinking_fields():
    """use_provider_thinking_default leaves both thinking fields off the request."""
    service = _service(settings=QwenLLMService.Settings(use_provider_thinking_default=True))

    with patch("pipecat.services.llm_service.logger") as mock_logger:
        params = service.build_chat_completion_params({"messages": []})
        service.build_chat_completion_params({"messages": []})

    extra_body = params.get("extra_body") or {}

    assert "enable_thinking" not in extra_body
    assert "preserve_thinking" not in extra_body
    mock_logger.debug.assert_called_once()
    assert "runs at Qwen's default" in mock_logger.debug.call_args.args[0]


def test_model_only_update_keeps_thinking_on():
    """A settings update that omits thinking leaves the stored value alone."""
    service = _service(settings=QwenLLMService.Settings(enable_thinking=True))

    service._settings.apply_update(QwenLLMService.Settings(model="qwen-max"))
    extra_body = _extra_body(service)

    assert service._settings.model == "qwen-max"
    assert extra_body["enable_thinking"] is True
    assert extra_body["preserve_thinking"] is True


def _thought(text: str) -> LLMSpecificMessage:
    """A Qwen thought as the assistant aggregator stores it."""
    return LLMSpecificMessage(
        llm="qwen",
        message={"type": "thought", "text": text, "signature": None},
    )


@pytest.mark.asyncio
async def test_thought_is_sent_back_as_reasoning_content():
    """A stored thought is the next assistant message's reasoning, including tool calls.

    The thought message itself is not a request message. A thought with no
    following assistant message is dropped. The context is left unchanged.
    """
    earlier = {"role": "assistant", "content": "Earlier"}
    greeting = {"role": "assistant", "content": "Hello"}
    tool_call = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }
        ],
    }
    context = LLMContext(
        messages=[
            earlier,
            {"role": "user", "content": "Hi"},
            _thought("checked the calendar"),
            _thought(" and the time"),
            greeting,
            _thought("need a tool"),
            tool_call,
            _thought("still thinking"),
        ]
    )
    service = _service()

    params = await service.get_llm_adapter().get_llm_invocation_params(
        context, convert_developer_to_user=True
    )
    messages = params["messages"]

    assert service.get_llm_adapter().id_for_llm_specific_messages == "qwen"
    assert [message.get("role") for message in messages] == [
        "assistant",
        "user",
        "assistant",
        "assistant",
    ]
    assert "reasoning_content" not in messages[0]
    assert messages[2]["reasoning_content"] == "checked the calendar and the time"
    assert messages[2]["content"] == "Hello"
    assert messages[3]["reasoning_content"] == "need a tool"
    assert messages[3]["tool_calls"][0]["id"] == "call_1"
    assert all(message.get("type") != "thought" for message in messages)
    assert all("still thinking" not in str(message) for message in messages)
    assert "reasoning_content" not in earlier
    assert "reasoning_content" not in greeting
    assert "reasoning_content" not in tool_call


class _FakeStream:
    """Minimal asynchronous completion stream."""

    def __init__(self, chunks):
        self._chunks = chunks
        self.closed = False

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for chunk in self._chunks:
            yield chunk

    async def close(self):
        self.closed = True


def _chunk(*, reasoning_content=None, content=None, tool_calls=None, model_extra=None):
    """Build a chat completion chunk with an optional reasoning field."""
    return SimpleNamespace(
        usage=None,
        model=None,
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(
                    reasoning_content=reasoning_content,
                    content=content,
                    tool_calls=tool_calls,
                    model_extra=model_extra,
                )
            )
        ],
    )


def _frame_kinds(frames) -> list:
    """Reduce pushed frames to the thought and spoken-text sequence."""
    kinds = []
    for frame in frames:
        if isinstance(frame, LLMThoughtStartFrame):
            kinds.append(("start", frame.append_to_context, frame.llm))
        elif isinstance(frame, LLMThoughtTextFrame):
            kinds.append(("text", frame.text))
        elif isinstance(frame, LLMThoughtEndFrame):
            kinds.append("end")
        elif isinstance(frame, LLMTextFrame):
            kinds.append(("spoken", frame.text))
    return kinds


async def _run_stream(service: QwenLLMService, stream: _FakeStream) -> list:
    """Run one completion against a fake stream and return the pushed frames."""
    pushed = []

    async def capture(frame, *args, **kwargs):
        pushed.append(frame)

    service.push_frame = capture
    with patch.object(
        OpenAILLMService,
        "get_chat_completions",
        AsyncMock(return_value=stream),
    ):
        await service._process_context(LLMContext(messages=[{"role": "user", "content": "Hi"}]))
    return pushed


@pytest.mark.asyncio
async def test_thinking_stream_pushes_thought_frames_then_spoken_text():
    """Reasoning is a thought; the following content is still spoken."""
    service = _service(settings=QwenLLMService.Settings(enable_thinking=True))
    stream = _FakeStream(
        [
            _chunk(reasoning_content="Let me think"),
            _chunk(reasoning_content=None, model_extra={"reasoning_content": " harder"}),
            _chunk(content="The answer"),
        ]
    )

    pushed = await _run_stream(service, stream)

    assert _frame_kinds(pushed) == [
        ("start", True, "qwen"),
        ("text", "Let me think"),
        ("text", " harder"),
        "end",
        ("spoken", "The answer"),
    ]
    assert stream.closed


@pytest.mark.asyncio
async def test_open_thought_ends_when_the_stream_ends():
    """A thought with no spoken content still closes when the stream ends."""
    service = _service(settings=QwenLLMService.Settings(enable_thinking=True))
    stream = _FakeStream([_chunk(reasoning_content="Let me think")])

    pushed = await _run_stream(service, stream)

    assert _frame_kinds(pushed) == [
        ("start", True, "qwen"),
        ("text", "Let me think"),
        "end",
    ]
    assert stream.closed


@pytest.mark.asyncio
async def test_thinking_off_ignores_reasoning_content():
    """With thinking off, reasoning text is not a thought and the answer is spoken."""
    service = _service()
    stream = _FakeStream(
        [
            _chunk(reasoning_content="Let me think"),
            _chunk(content="The answer"),
        ]
    )

    pushed = await _run_stream(service, stream)

    assert _frame_kinds(pushed) == [("spoken", "The answer")]


@pytest.mark.asyncio
async def test_extra_body_thinking_on_pushes_thought_frames():
    """Thinking turned on in extra_body still becomes thought frames, then spoken text."""
    service = _service(
        settings=QwenLLMService.Settings(extra={"extra_body": {"enable_thinking": True}})
    )
    stream = _FakeStream(
        [
            _chunk(reasoning_content="Let me think"),
            _chunk(content="The answer"),
        ]
    )

    pushed = await _run_stream(service, stream)

    assert _frame_kinds(pushed) == [
        ("start", True, "qwen"),
        ("text", "Let me think"),
        "end",
        ("spoken", "The answer"),
    ]
    assert stream.closed


@pytest.mark.asyncio
async def test_extra_body_thinking_off_ignores_reasoning_content():
    """Thinking turned off in extra_body ignores reasoning even when the setting is on."""
    service = _service(
        settings=QwenLLMService.Settings(
            enable_thinking=True,
            extra={"extra_body": {"enable_thinking": False}},
        )
    )
    stream = _FakeStream(
        [
            _chunk(reasoning_content="Let me think"),
            _chunk(content="The answer"),
        ]
    )

    pushed = await _run_stream(service, stream)

    assert _frame_kinds(pushed) == [("spoken", "The answer")]


@pytest.mark.asyncio
async def test_provider_thinking_default_pushes_thought_frames():
    """When the request leaves thinking to the model, reasoning still becomes thought frames."""
    service = _service(settings=QwenLLMService.Settings(use_provider_thinking_default=True))
    stream = _FakeStream(
        [
            _chunk(reasoning_content="Let me think"),
            _chunk(content="The answer"),
        ]
    )

    pushed = await _run_stream(service, stream)

    assert _frame_kinds(pushed) == [
        ("start", True, "qwen"),
        ("text", "Let me think"),
        "end",
        ("spoken", "The answer"),
    ]
    assert stream.closed
