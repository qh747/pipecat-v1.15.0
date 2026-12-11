#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for SiliconFlowSTTService request and response handling."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pipecat.frames.frames import TranscriptionFrame
from pipecat.services.siliconflow.stt import SiliconFlowSTTService

DEFAULT_MODEL = "FunAudioLLM/SenseVoiceSmall"
AUDIO = b"\x00\x01" * 8


def _service(**settings) -> SiliconFlowSTTService:
    return SiliconFlowSTTService(
        api_key="test-key",
        settings=SiliconFlowSTTService.Settings(**settings) if settings else None,
    )


def _mock_transcription(service: SiliconFlowSTTService, text: str) -> AsyncMock:
    create = AsyncMock(return_value=SimpleNamespace(text=text))
    service._client.audio.transcriptions.create = create
    return create


async def _frames(service: SiliconFlowSTTService) -> list:
    return [frame async for frame in service.run_stt(AUDIO)]


def test_requires_api_key():
    """SiliconFlow must not fall back to OPENAI_API_KEY."""
    with pytest.raises(ValueError):
        SiliconFlowSTTService(api_key="")


@pytest.mark.asyncio
async def test_transcribe_sends_only_file_and_model():
    """SiliconFlow's transcription endpoint accepts only file and model."""
    service = _service()
    create = _mock_transcription(service, "hello")

    await _frames(service)

    assert create.await_args.kwargs == {
        "file": ("audio.wav", AUDIO, "audio/wav"),
        "model": DEFAULT_MODEL,
    }


@pytest.mark.asyncio
async def test_settings_model_override():
    """A model set through settings reaches the request."""
    service = _service(model="TeleAI/TeleSpeechASR")
    create = _mock_transcription(service, "hello")

    await _frames(service)

    assert create.await_args.kwargs["model"] == "TeleAI/TeleSpeechASR"


@pytest.mark.asyncio
async def test_yields_transcription_frame():
    """A non-empty transcription is pushed downstream."""
    service = _service()
    _mock_transcription(service, "你好")

    frames = await _frames(service)

    assert len(frames) == 1
    assert isinstance(frames[0], TranscriptionFrame)
    assert frames[0].text == "你好"


@pytest.mark.asyncio
async def test_empty_transcription_not_pushed():
    """Empty transcriptions are discarded by default."""
    service = _service()
    _mock_transcription(service, "   ")

    assert await _frames(service) == []
