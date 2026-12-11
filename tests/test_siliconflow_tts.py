#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for SiliconFlowTTSService request and response handling."""

import pytest

from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame
from pipecat.services.siliconflow.tts import SiliconFlowTTSService

DEFAULT_MODEL = "FunAudioLLM/CosyVoice2-0.5B"
DEFAULT_VOICE = "FunAudioLLM/CosyVoice2-0.5B:alex"


class _FakeContent:
    """Async iterator over response chunks."""

    def __init__(self, chunks):
        self._chunks = chunks

    async def iter_chunked(self, size):
        for chunk in self._chunks:
            yield chunk


class _FakeResponse:
    """Stand-in for an aiohttp response."""

    def __init__(self, *, status=200, chunks=(), data=None, text=""):
        self.status = status
        self.content = _FakeContent(list(chunks))
        self._data = data
        self._text = text

    async def json(self):
        if self._data is None:
            raise ValueError("no JSON body")
        return self._data

    async def text(self, *, errors="strict"):
        return self._text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FakeSession:
    """Records each POST and returns the configured response."""

    def __init__(self, response):
        self.response = response
        self.posts = []
        self.closed = False

    def post(self, url, *, json=None, headers=None):
        self.posts.append({"url": url, "json": json, "headers": headers})
        return self.response


def _service(session, *, sample_rate=24000, **settings) -> SiliconFlowTTSService:
    service = SiliconFlowTTSService(
        api_key="test-key",
        aiohttp_session=session,
        settings=SiliconFlowTTSService.Settings(**settings) if settings else None,
    )
    service._sample_rate = sample_rate
    return service


async def _frames(service: SiliconFlowTTSService, text: str = "你好") -> list:
    return [frame async for frame in service.run_tts(text, "ctx")]


def test_requires_api_key():
    """SiliconFlow TTS cannot run without an API key."""
    with pytest.raises(ValueError):
        SiliconFlowTTSService(api_key="")


@pytest.mark.asyncio
async def test_posts_expected_payload_and_headers():
    """The default request sends PCM at a supported rate."""
    session = _FakeSession(_FakeResponse(chunks=[b"\x00\x01"]))
    service = _service(session)

    frames = await _frames(service)

    assert session.posts[0]["url"] == "https://api.siliconflow.cn/v1/audio/speech"
    assert session.posts[0]["json"] == {
        "model": DEFAULT_MODEL,
        "input": "你好",
        "voice": DEFAULT_VOICE,
        "response_format": "pcm",
        "sample_rate": 24000,
    }
    assert session.posts[0]["headers"]["Authorization"] == "Bearer test-key"
    assert len(frames) == 1
    assert isinstance(frames[0], TTSAudioRawFrame)


@pytest.mark.asyncio
async def test_settings_model_and_voice_override():
    """Model and voice settings replace the defaults."""
    session = _FakeSession(_FakeResponse(chunks=[b"\x00\x01"]))
    service = _service(
        session,
        model="fishaudio/fish-speech-1.5",
        voice="fishaudio/fish-speech-1.5:anna",
    )

    await _frames(service)

    payload = session.posts[0]["json"]
    assert payload["model"] == "fishaudio/fish-speech-1.5"
    assert payload["voice"] == "fishaudio/fish-speech-1.5:anna"


@pytest.mark.asyncio
async def test_forwards_speed_and_gain():
    """Speed and gain settings reach the request body."""
    session = _FakeSession(_FakeResponse(chunks=[b"\x00\x01"]))
    service = _service(session, speed=1.2, gain=-3.0)

    await _frames(service)

    payload = session.posts[0]["json"]
    assert payload["speed"] == 1.2
    assert payload["gain"] == -3.0


@pytest.mark.asyncio
async def test_streams_audio_frames():
    """Chunks are emitted as audio frames with their source sample rate."""
    chunks = [b"\x00\x01" * 10, b"\x02\x03" * 5]
    session = _FakeSession(_FakeResponse(chunks=chunks))
    service = _service(session)

    frames = await _frames(service)

    assert all(isinstance(frame, TTSAudioRawFrame) for frame in frames)
    assert {frame.sample_rate for frame in frames} == {24000}
    assert sum(len(frame.audio) for frame in frames) == sum(len(chunk) for chunk in chunks)


@pytest.mark.asyncio
async def test_reports_api_error_with_status_and_message():
    """A failed request yields an error with the status and API message."""
    session = _FakeSession(
        _FakeResponse(status=429, data={"code": 20012, "message": "rate limited"})
    )
    service = _service(session)

    frames = await _frames(service)

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "429" in frames[0].error
    assert "rate limited" in frames[0].error


@pytest.mark.asyncio
async def test_uses_supported_pipeline_sample_rate():
    """A pipeline rate SiliconFlow supports is requested directly."""
    session = _FakeSession(_FakeResponse(chunks=[b"\x00\x01"]))
    service = _service(session, sample_rate=16000)

    frames = await _frames(service)

    assert session.posts[0]["json"]["sample_rate"] == 16000
    assert frames[0].sample_rate == 16000


@pytest.mark.asyncio
async def test_falls_back_for_unsupported_pipeline_sample_rate():
    """An unsupported pipeline rate falls back to 24 kHz."""
    session = _FakeSession(_FakeResponse(chunks=[b"\x00\x01"]))
    service = _service(session, sample_rate=22050)

    frames = await _frames(service)

    assert session.posts[0]["json"]["sample_rate"] == 24000
    assert frames[0].sample_rate == 24000
