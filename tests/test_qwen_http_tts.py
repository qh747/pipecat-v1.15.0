#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for QwenHttpTTSService request and SSE playback."""

import base64
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame
from pipecat.services.qwen.tts import QwenHttpTTSService

_WORKSPACE_ID = "tts-ws-123"
_PATH = "/api/v1/services/audio/tts/SpeechSynthesizer"


def test_workspace_id_is_required():
    """Constructing with only an API key raises TypeError."""
    with pytest.raises(TypeError, match="workspace_id"):
        QwenHttpTTSService(api_key="test-key")


def _context(response: MagicMock) -> MagicMock:
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=response)
    context.__aexit__ = AsyncMock(return_value=None)
    return context


def _sse(payload: dict) -> bytes:
    return f"event:result\ndata:{json.dumps(payload)}\n\n".encode()


def _synthesis(pcm: bytes) -> dict:
    return {
        "output": {
            "type": "sentence-synthesis",
            "audio": {"data": base64.b64encode(pcm).decode()},
            "finish_reason": "null",
        }
    }


def _stop() -> dict:
    return {"output": {"audio": {"data": ""}, "finish_reason": "stop"}}


async def _stream(*parts: bytes):
    for part in parts:
        yield part


def _mock_post(session: MagicMock, *parts: bytes, status: int = 200, text: str = "") -> None:
    response = MagicMock()
    response.status = status
    response.text = AsyncMock(return_value=text)
    response.content = _stream(*parts)
    session.post.return_value = _context(response)


def _service(session: MagicMock, **kwargs) -> QwenHttpTTSService:
    service = QwenHttpTTSService(
        api_key="test-key",
        workspace_id=_WORKSPACE_ID,
        aiohttp_session=session,
        sample_rate=24000,
        **kwargs,
    )
    service._sample_rate = 24000
    return service


async def _frames(service: QwenHttpTTSService, text: str = "你好。") -> list:
    return [frame async for frame in service.run_tts(text, "ctx-1")]


@pytest.mark.asyncio
async def test_default_request_posts_sse_to_the_workspace_host():
    """A default synthesis posts the Beijing workspace URL, the SSE header, and PCM settings."""
    session = MagicMock()
    _mock_post(session, _sse(_stop()))

    await _frames(_service(session))

    session.post.assert_called_once()
    args, kwargs = session.post.call_args
    assert args[0] == f"https://{_WORKSPACE_ID}.cn-beijing.maas.aliyuncs.com{_PATH}"
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert kwargs["headers"]["Content-Type"] == "application/json"
    assert kwargs["headers"]["X-DashScope-SSE"] == "enable"
    assert kwargs["json"] == {
        "model": "qwen-audio-3.1-tts-flash",
        "input": {
            "text": "你好。",
            "voice": "longanhuan_v3.1",
            "format": "pcm",
            "sample_rate": 24000,
            "volume": 50,
            "rate": 1.0,
            "pitch": 1.0,
        },
    }


@pytest.mark.asyncio
async def test_mandarin_omits_language_hints_and_a_dialect_sends_one():
    """Empty, Mandarin, and English omit language_hints. Any other value is sent."""
    session = MagicMock()
    _mock_post(session, _sse(_stop()))
    await _frames(_service(session, settings=QwenHttpTTSService.Settings(language="zh")))
    assert "language_hints" not in session.post.call_args.kwargs["json"]["input"]

    session = MagicMock()
    _mock_post(session, _sse(_stop()))
    await _frames(_service(session, settings=QwenHttpTTSService.Settings(language="zh-sh")))
    assert session.post.call_args.kwargs["json"]["input"]["language_hints"] == ["zh-sh"]


@pytest.mark.asyncio
async def test_instruction_is_sent_only_when_set():
    """A non-empty instruction is an input field."""
    session = MagicMock()
    _mock_post(session, _sse(_stop()))

    await _frames(_service(session, settings=QwenHttpTTSService.Settings(instruction="轻轻地")))

    assert session.post.call_args.kwargs["json"]["input"]["instruction"] == "轻轻地"


@pytest.mark.asyncio
async def test_pcm_chunks_yield_in_order_through_the_stop_event():
    """PCM from sentence-synthesis is yielded in order, and the stream is read through stop."""
    first = b"\x01\x00\x02\x00"
    second = b"\x03\x00\x04\x00"
    split = _sse(_synthesis(second))
    midpoint = len(split) // 2
    session = MagicMock()
    _mock_post(
        session,
        _sse(_synthesis(first)),
        split[:midpoint],
        split[midpoint:],
        _sse(_stop()),
    )

    frames = await _frames(_service(session))

    audio = [frame for frame in frames if isinstance(frame, TTSAudioRawFrame)]
    assert [frame.audio for frame in audio] == [first, second]
    assert [(frame.sample_rate, frame.num_channels, frame.context_id) for frame in audio] == [
        (24000, 1, "ctx-1"),
        (24000, 1, "ctx-1"),
    ]


@pytest.mark.asyncio
async def test_a_stream_that_ends_without_stop_is_an_error():
    """run_tts does not finish successfully unless finish_reason is stop."""
    session = MagicMock()
    _mock_post(session, _sse(_synthesis(b"\x01\x00")))

    frames = await _frames(_service(session))

    assert any(isinstance(frame, TTSAudioRawFrame) for frame in frames)
    errors = [frame for frame in frames if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "finish_reason" in errors[0].error


@pytest.mark.asyncio
async def test_http_error_yields_an_error_frame():
    """A non-200 response becomes an ErrorFrame and the body is not read as audio."""
    session = MagicMock()
    _mock_post(session, status=400, text="unknown voice")

    frames = await _frames(_service(session))

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "400" in frames[0].error
    assert "unknown voice" in frames[0].error
