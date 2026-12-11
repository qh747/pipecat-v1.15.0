#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""SiliconFlow text-to-speech service implementation.

This module provides integration with SiliconFlow's speech API for converting
text to speech.
"""

from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

import aiohttp
from loguru import logger

from pipecat.frames.frames import CancelFrame, EndFrame, ErrorFrame, Frame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

# PCM sample rates SiliconFlow's speech API accepts.
_SUPPORTED_PCM_RATES = {8000, 16000, 24000, 32000, 44100}
_DEFAULT_PCM_RATE = 24000


@dataclass
class SiliconFlowTTSSettings(TTSSettings):
    """Settings for the SiliconFlow text-to-speech service.

    The preset voices embed their model, such as
    ``FunAudioLLM/CosyVoice2-0.5B:alex``, so change ``voice`` together with
    ``model``. A user-defined voice URI (``speech:...``) is also accepted.

    Parameters:
        speed: Speech speed from 0.25 to 4.0. ``None`` uses the API default.
        gain: Audio gain in dB from -10 to 10. ``None`` uses the API default.
    """

    speed: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    gain: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class SiliconFlowTTSService(TTSService):
    """SiliconFlow text-to-speech service.

    Streams PCM audio from SiliconFlow's speech API. The default model is
    ``FunAudioLLM/CosyVoice2-0.5B`` with the ``alex`` system voice. The API
    returns PCM at a sample rate the model supports, and the base class
    resamples it to the pipeline's output rate as it plays.

    Example::

        tts = SiliconFlowTTSService(
            api_key=os.getenv("SILICONFLOW_API_KEY"),
            settings=SiliconFlowTTSService.Settings(
                model="FunAudioLLM/CosyVoice2-0.5B",
                voice="FunAudioLLM/CosyVoice2-0.5B:alex",
            ),
        )
    """

    Settings = SiliconFlowTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.siliconflow.cn/v1",
        aiohttp_session: aiohttp.ClientSession | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the SiliconFlow text-to-speech service.

        Args:
            api_key: SiliconFlow API key for authentication.
            base_url: Base URL for the SiliconFlow API. Use
                ``https://api.siliconflow.com/v1`` for the international site.
            aiohttp_session: Shared aiohttp session for HTTP requests. When
                omitted, the service creates and owns its own session.
            settings: Runtime-updatable settings.
            **kwargs: Additional arguments passed to ``TTSService``.
        """
        if not api_key:
            raise ValueError(f"{type(self).__name__} requires an api_key.")

        default_settings = self.Settings(
            model="FunAudioLLM/CosyVoice2-0.5B",
            voice="FunAudioLLM/CosyVoice2-0.5B:alex",
            language=None,
            speed=None,
            gain=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._session = aiohttp_session
        self._owns_session = aiohttp_session is None

    def can_generate_metrics(self) -> bool:
        """Whether this service can generate processing metrics.

        Returns:
            True, as this service supports metric generation.
        """
        return True

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Generate speech from text using SiliconFlow's speech API.

        Args:
            text: The text to synthesize into speech.
            context_id: The audio context this request speaks into.

        Yields:
            Audio frames with the synthesized speech, or an error frame if
            synthesis fails.
        """
        model = assert_given(self._settings.model)
        voice = assert_given(self._settings.voice)
        if not model:
            yield ErrorFrame(error="SiliconFlow TTS model must be specified")
            return
        if not voice:
            yield ErrorFrame(error="SiliconFlow TTS voice must be specified")
            return

        sample_rate = (
            self.sample_rate if self.sample_rate in _SUPPORTED_PCM_RATES else _DEFAULT_PCM_RATE
        )
        payload: dict[str, Any] = {
            "model": model,
            "input": text,
            "voice": voice,
            "response_format": "pcm",
            "sample_rate": sample_rate,
        }

        speed = assert_given(self._settings.speed)
        if speed is not None:
            payload["speed"] = speed
        gain = assert_given(self._settings.gain)
        if gain is not None:
            payload["gain"] = gain

        session = self._session_or_create()
        try:
            async with session.post(
                f"{self._base_url}/audio/speech",
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            ) as response:
                if response.status != 200:
                    message = await _error_message(response)
                    yield ErrorFrame(error=f"SiliconFlow API error ({response.status}): {message}")
                    return

                await self.start_tts_usage_metrics(text)

                async for frame in self._stream_audio_frames_from_iterator(
                    response.content.iter_chunked(self.chunk_size),
                    in_sample_rate=sample_rate,
                    context_id=context_id,
                ):
                    await self.stop_ttfb_metrics()
                    yield frame
        except Exception as e:
            logger.error(f"{self} error getting audio: {e}")
            yield ErrorFrame(error=f"SiliconFlow TTS error: {e}", exception=e)

    async def stop(self, frame: EndFrame):
        """Stop the service and close its own HTTP session.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._close_session()

    async def cancel(self, frame: CancelFrame):
        """Cancel the service and close its own HTTP session.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._close_session()

    async def cleanup(self):
        """Close the service's own HTTP session at teardown."""
        await super().cleanup()
        await self._close_session()

    def _session_or_create(self) -> aiohttp.ClientSession:
        """Return the shared session, creating one when the service owns it."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
            self._owns_session = True
        return self._session

    async def _close_session(self):
        if self._owns_session and self._session and not self._session.closed:
            await self._session.close()
        if self._owns_session:
            self._session = None


async def _error_message(response: aiohttp.ClientResponse) -> str:
    """Return the error message from a failed SiliconFlow response."""
    try:
        data = await response.json()
    except Exception:
        try:
            return await response.text()
        except Exception:
            return "unknown error"
    if isinstance(data, dict) and data.get("message"):
        return str(data["message"])
    return str(data)
