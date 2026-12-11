#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""SiliconFlow speech-to-text service implementation.

This module provides integration with SiliconFlow's audio transcriptions API
for converting speech to text.
"""

from dataclasses import dataclass

from openai.types.audio import Transcription

from pipecat.services.whisper.base_stt import BaseWhisperSTTService
from pipecat.utils.types import assert_given


@dataclass
class SiliconFlowSTTSettings(BaseWhisperSTTService.Settings):
    """Settings for the SiliconFlow speech-to-text service.

    SiliconFlow accepts only ``model``. ``language``, ``prompt`` and
    ``temperature`` are kept for the shared Whisper-compatible interface but
    are not sent to the API.
    """

    pass


class SiliconFlowSTTService(BaseWhisperSTTService):
    """SiliconFlow speech-to-text service.

    Transcribes VAD-segmented speech with SiliconFlow's audio transcriptions
    API. The official models are ``FunAudioLLM/SenseVoiceSmall`` and
    ``TeleAI/TeleSpeechASR``; any other model SiliconFlow exposes can be set
    through ``settings``.

    Example::

        stt = SiliconFlowSTTService(
            api_key=os.getenv("SILICONFLOW_API_KEY"),
            settings=SiliconFlowSTTService.Settings(
                model="FunAudioLLM/SenseVoiceSmall",
            ),
        )
    """

    Settings = SiliconFlowSTTSettings
    _settings: Settings

    # Without an explicit key, the OpenAI client falls back to
    # OPENAI_API_KEY and would send it to SiliconFlow.
    _requires_api_key = True

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.siliconflow.cn/v1",
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the SiliconFlow speech-to-text service.

        Args:
            api_key: SiliconFlow API key for authentication.
            base_url: Base URL for the SiliconFlow API. Use
                ``https://api.siliconflow.com/v1`` for the international site.
            settings: Runtime-updatable settings.
            **kwargs: Additional arguments passed to ``BaseWhisperSTTService``.
        """
        default_settings = self.Settings(model="FunAudioLLM/SenseVoiceSmall")
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            api_key=api_key,
            base_url=base_url,
            settings=default_settings,
            **kwargs,
        )

    async def _transcribe(self, audio: bytes) -> Transcription:
        """Transcribe audio with SiliconFlow's audio transcriptions API.

        Args:
            audio: Raw audio bytes in WAV format.

        Returns:
            The transcription returned by SiliconFlow.
        """
        model = assert_given(self._settings.model)
        assert model is not None
        return await self._client.audio.transcriptions.create(
            file=("audio.wav", audio, "audio/wav"),
            model=model,
        )
