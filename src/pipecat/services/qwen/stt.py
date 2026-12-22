#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Qwen speech-to-text service implementation.

Uses Alibaba Cloud Bailian's real-time Qwen-Audio ASR WebSocket API.
"""

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field, fields
from typing import Any, Literal

from loguru import logger
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_latency import DEFAULT_TTFS_P99
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given

#: Language hints the streaming model accepts. Anything else is left to
#: automatic language detection.
_SUPPORTED_LANGUAGE_HINTS = {
    "zh",
    "en",
    "ja",
    "ko",
    "vi",
    "th",
    "id",
    "ms",
    "tl",
    "hi",
    "ar",
    "fr",
    "de",
    "es",
    "pt",
    "ru",
    "it",
    "nl",
    "sv",
    "da",
    "fi",
    "no",
    "el",
    "pl",
    "cs",
    "hu",
    "ro",
    "bg",
    "hr",
    "sk",
}

#: Error codes that mean the request itself is wrong, so reconnecting would
#: fail the same way.
_ERROR_CATEGORIES = (
    (("AUTH_",), ErrorCategory.AUTHENTICATION),
    (("PERMISSION_",), ErrorCategory.AUTHORIZATION),
    (("UNSUPPORTED_", "INVALID_", "MODEL_"), ErrorCategory.INVALID_REQUEST),
)

_REGION_URL = "wss://{workspace_id}.{region}.maas.aliyuncs.com/api-ws/v1/inference"

#: Seconds to wait for the server to confirm a new ASR session.
_SESSION_START_TIMEOUT = 10.0

#: Seconds to wait for ``task-finished`` when closing a session.
_FINISH_TIMEOUT = 2.0


@dataclass
class QwenSTTSettings(STTSettings):
    """Settings for :class:`QwenSTTService`.

    Fields that ``run-task`` sends are connection-level, so changing one
    reconnects the session. ``extra`` is stored and is not sent.

    Parameters:
        keep_dialect: Keep dialect expressions in the transcript instead of
            rewriting them as standard Mandarin.
        vad_model: Server-side VAD model, either ``"far_field_meeting_16k"``
            (default) or ``"near_meeting_16k"``.
        max_sentence_silence: Milliseconds of silence that end a sentence.
            Valid range is 200–6000; the service default is 800.
        multi_threshold_mode_enabled: Whether to use the provider's
            multi-threshold VAD mode, which avoids cutting long sentences.
        speech_noise_threshold: VAD sensitivity from -1.0 to 1.0. ``None``
            leaves the provider default in place.
        vocabulary: Inline hotwords as ``{word: weight}``, weight 1–5 or 50.
        vocabulary_id: ID of a precompiled hotword list.
        special_word_filter: Sensitive-word filtering rules sent as a JSON
            string. Pass a dict; the service serializes it.
        heartbeat: Ask the server to send heartbeat results, which keeps a
            silent connection from timing out.
    """

    keep_dialect: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    vad_model: str | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    max_sentence_silence: int | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    multi_threshold_mode_enabled: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speech_noise_threshold: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    vocabulary: dict[str, int] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    vocabulary_id: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    special_word_filter: dict[str, Any] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    heartbeat: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class QwenSTTService(WebsocketSTTService):
    """Speech-to-text service using Alibaba Cloud Bailian's real-time ASR API.

    Sends audio over a persistent WebSocket session and receives one
    ``result-generated`` event per update. Every ``sentence_end`` result is
    pushed as a finalized :class:`~pipecat.frames.frames.TranscriptionFrame`;
    other results are pushed as
    :class:`~pipecat.frames.frames.InterimTranscriptionFrame`.

    A provider *sentence* is not a pipecat user turn: the server ends a
    sentence after ``max_sentence_silence`` (800 ms by default) of silence,
    while turn detection stays with the pipeline's VAD and user turn
    strategies. Internal session state uses *session* terminology, since
    "task" in pipecat refers to asyncio tasks; protocol fields keep the
    provider's ``task`` wording (``task_id``, ``run-task``).

    The service requires a Bailian workspace ID; the endpoint is
    ``wss://{workspace_id}.{region}.maas.aliyuncs.com/api-ws/v1/inference``.

    Example::

        stt = QwenSTTService(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            workspace_id=os.getenv("DASHSCOPE_WORKSPACE_ID"),
            settings=QwenSTTService.Settings(
                model="qwen-audio-3.1-asr-flash-streaming",
                language=Language.ZH,
            ),
        )
    """

    Settings = QwenSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        workspace_id: str,
        region: Literal["cn-beijing", "ap-southeast-1", "eu-central-1"] = "cn-beijing",
        ws_url: str | None = None,
        context: list[dict[str, Any]] | None = None,
        sample_rate: int | None = None,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = DEFAULT_TTFS_P99,
        **kwargs,
    ):
        """Initialize the Qwen STT service.

        Args:
            api_key: Bailian API key.
            workspace_id: Bailian workspace ID, used as the endpoint's
                subdomain.
            region: Bailian region.
            ws_url: Complete WebSocket URL. Overrides ``workspace_id`` and
                ``region`` when set.
            context: Initial conversation context (up to five user and five
                assistant turns, 400 characters per turn).
            sample_rate: Audio sample rate in Hz. If None, uses the pipeline
                sample rate.
            settings: Runtime-updatable settings.
            ttfs_p99_latency: P99 latency from speech end to final transcript
                in seconds. Defaults to the framework-wide placeholder until
                measured.
            **kwargs: Additional arguments passed to
                :class:`~pipecat.services.stt_service.WebsocketSTTService`.
        """
        default_settings = self.Settings(
            model="qwen-audio-3.1-asr-flash-streaming",
            language=None,
            keep_dialect=False,
            vad_model="far_field_meeting_16k",
            max_sentence_silence=800,
            multi_threshold_mode_enabled=False,
            speech_noise_threshold=None,
            vocabulary=None,
            vocabulary_id=None,
            special_word_filter=None,
            heartbeat=True,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._workspace_id = workspace_id
        self._region = region
        self._ws_url = ws_url
        self._context = context

        self._task_id: str | None = None
        self._session_started = asyncio.Event()
        self._session_finished = asyncio.Event()
        self._first_connect = True
        self._buffer_audio = True
        self._pending_audio = bytearray()
        self._last_interim: dict[int, str] = {}
        self._receive_task: asyncio.Task | None = None

    def can_generate_metrics(self) -> bool:
        """Whether the service generates processing metrics.

        Returns:
            True, as the service reports STT TTFB and usage.
        """
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a pipecat language to a Bailian language hint.

        Args:
            language: The language to convert.

        Returns:
            The base language code when the streaming model accepts it, or
            ``None`` to leave language detection automatic.
        """
        code = str(language.value).split("-")[0].lower()
        return code if code in _SUPPORTED_LANGUAGE_HINTS else None

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._connect()

    async def _connect(self):
        """Open the WebSocket and start the receive loop."""
        await super()._connect()
        await self._connect_websocket()

        # Started even when the connection failed: the receive loop retries.
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        """Finish the ASR session, then close the WebSocket."""
        await super()._disconnect()

        if (
            self._websocket
            and self._websocket.state is State.OPEN
            and self._task_id
            and self._session_started.is_set()
        ):
            self._session_finished.clear()
            try:
                await self._websocket.send(json.dumps(self._build_finish_task()))
                # A settings-driven reconnect finishes in the background; only
                # a real stop waits for the server to confirm.
                if not self._reconnecting:
                    await asyncio.wait_for(self._session_finished.wait(), timeout=_FINISH_TIMEOUT)
            except TimeoutError:
                logger.warning(f"{self}: timed out waiting for the ASR session to finish")
            except Exception as e:
                logger.debug(f"{self}: could not finish the ASR session: {e}")

        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

        await self._disconnect_websocket()
        self._pending_audio.clear()

    async def _connect_websocket(self):
        """Open the WebSocket and start a new ASR session."""
        if self._websocket and self._websocket.state is State.OPEN:
            return

        logger.debug(f"{self}: connecting to {self._build_ws_url()}")

        self._task_id = str(uuid.uuid4())
        self._last_interim.clear()
        self._session_started.clear()
        # Buffer audio only while the first session starts or while the service
        # is reconnecting for a settings change, where replay is safe. After an
        # error, audio is dropped so nothing is transcribed twice.
        self._buffer_audio = self._first_connect or self._reconnecting

        try:
            self._websocket = await self._websocket_connect(
                self._build_ws_url(),
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
            )
            await self._websocket.send(json.dumps(self._build_run_task()))
        except Exception as e:
            self._websocket = None
            await self.push_error(f"{self}: unable to connect: {e}", exception=e)

    async def _disconnect_websocket(self):
        """Close the WebSocket and reset session state."""
        try:
            if self._websocket:
                logger.debug(f"{self}: disconnecting from Qwen")
                await self._websocket.close()
        except Exception as e:
            await self.push_error(f"{self}: error closing websocket: {e}", exception=e)
        finally:
            self._websocket = None
            self._task_id = None
            self._session_started.clear()
            self._session_finished.clear()
            await self._call_event_handler("on_disconnected")

    async def _receive_messages(self):
        """Receive ASR events until the connection closes."""
        messages = aiter(self._get_websocket())

        if not await self._receive_until_confirmed(
            messages,
            self._session_started,
            self._process_message,
            _SESSION_START_TIMEOUT,
        ):
            return

        self._first_connect = False
        await self._call_event_handler("on_connected")
        await self._flush_pending_audio()

        try:
            async for message in messages:
                await self._process_message(message)
        finally:
            self._session_started.clear()

    async def _process_message(self, message: str | bytes):
        """Dispatch one server event.

        Args:
            message: The raw WebSocket message.
        """
        try:
            data = json.loads(message)
        except (json.JSONDecodeError, TypeError, UnicodeDecodeError):
            logger.warning(f"{self}: received a non-JSON message: {message!r}")
            return

        if not isinstance(data, dict):
            logger.warning(f"{self}: received an unexpected message: {data!r}")
            return

        header = data.get("header") or {}
        event = header.get("event")

        if event == "task-started":
            self._session_started.set()
        elif event == "result-generated":
            await self._handle_result(data.get("payload") or {})
        elif event == "task-failed":
            await self._handle_task_failed(data)
        elif event == "task-finished":
            self._session_finished.set()
        else:
            logger.trace(f"{self}: ignoring event {event!r}")

    async def _handle_result(self, payload: dict[str, Any]):
        """Push one recognition result as an interim or final frame.

        Args:
            payload: The event's ``payload`` object.
        """
        output = payload.get("output") or {}
        sentence = output.get("sentence") or {}

        if sentence.get("heartbeat"):
            return

        text = str(sentence.get("text") or "").strip()
        if not text:
            return

        sentence_id = int(sentence.get("sentence_id") or 0)
        language = self._frame_language()

        if sentence.get("sentence_end"):
            self._last_interim.pop(sentence_id, None)
            await self._handle_transcription(text, True, language)
            await self.push_frame(
                TranscriptionFrame(
                    text,
                    self._user_id,
                    time_now_iso8601(),
                    language,
                    result=payload,
                    finalized=True,
                )
            )
        else:
            if self._last_interim.get(sentence_id) == text:
                return
            self._last_interim[sentence_id] = text
            await self.push_frame(
                InterimTranscriptionFrame(
                    text,
                    self._user_id,
                    time_now_iso8601(),
                    language,
                    result=payload,
                )
            )

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Handle a transcription result with tracing."""

    async def _handle_task_failed(self, data: dict[str, Any]):
        """Report a ``task-failed`` event, classifying configuration errors.

        Args:
            data: The full event, whose ``header`` carries the error code.
        """
        header = data.get("header") or {}
        payload = data.get("payload") or {}
        code = str(header.get("error_code") or payload.get("error_code") or "UNKNOWN")
        message = str(
            header.get("error_message") or payload.get("error_message") or "ASR session failed"
        )
        category = next(
            (category for prefixes, category in _ERROR_CATEGORIES if code.startswith(prefixes)),
            None,
        )
        await self.push_error(
            f"{self}: ASR session failed ({code}): {message}",
            category=category,
        )

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send audio to the active session.

        Audio that arrives before the session starts is buffered for at most
        one second on the first connection, and dropped while an errored
        connection reconnects.

        Args:
            audio: Raw 16-bit PCM audio bytes.

        Yields:
            Frame: None, or an ErrorFrame when the audio could not be sent.
        """
        if (
            self._websocket
            and self._websocket.state is State.OPEN
            and self._session_started.is_set()
        ):
            try:
                await self._websocket.send(audio)
            except Exception as e:
                self._session_started.clear()
                self._buffer_audio = False
                yield ErrorFrame(error=f"{self}: failed to send audio: {e}", exception=e)
        elif self._buffer_audio:
            self._buffer(audio)

        yield None

    def _buffer(self, audio: bytes):
        """Keep audio that arrives before the session is ready."""
        max_bytes = max(self.sample_rate * 2, 1)
        self._pending_audio.extend(audio)
        if len(self._pending_audio) > max_bytes:
            del self._pending_audio[: len(self._pending_audio) - max_bytes]

    async def _flush_pending_audio(self):
        """Send audio buffered while the session was starting."""
        if not self._pending_audio or not self._websocket:
            return
        audio = bytes(self._pending_audio)
        self._pending_audio.clear()
        try:
            await self._websocket.send(audio)
        except Exception as e:
            logger.warning(f"{self}: could not send buffered audio: {e}")

    async def update_context(self, context: list[dict[str, Any]]):
        """Replace the conversation context used to bias recognition.

        Args:
            context: Up to five user and five assistant turns, each at most
                400 characters.
        """
        self._context = context
        if (
            not self._websocket
            or self._websocket.state is not State.OPEN
            or not self._session_started.is_set()
            or not self._task_id
        ):
            return

        try:
            await self._websocket.send(json.dumps(self._build_continue_task()))
        except Exception as e:
            await self.push_error(f"{self}: failed to update context: {e}", exception=e)

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta and reconnect when the ``run-task`` payload changed.

        Args:
            delta: The settings delta to apply.

        Returns:
            The changed fields, mapped to their previous values.
        """
        previous_payload = self._build_run_task()["payload"]
        changed = await super()._update_settings(delta)
        if changed and self._build_run_task()["payload"] != previous_payload:
            await self._request_reconnect()
        return changed

    def _language_hint(self) -> str | None:
        """The configured language when the streaming model accepts it."""
        value = self._settings.language
        # The official model accepts these `language_hints` values.
        if isinstance(value, str) and value in _SUPPORTED_LANGUAGE_HINTS:
            return value
        return None

    def _frame_language(self) -> Language | None:
        """The language to report on transcripts, if a supported one is set."""
        hint = self._language_hint()
        if hint is None:
            return None
        try:
            return Language(hint)
        except ValueError:
            return None

    def _build_ws_url(self) -> str:
        """The WebSocket endpoint for the configured workspace and region."""
        if self._ws_url:
            return self._ws_url
        return _REGION_URL.format(workspace_id=self._workspace_id, region=self._region)

    def _event(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Build an event envelope for the active session."""
        return {
            "header": {
                "action": action,
                "task_id": self._task_id,
                "streaming": "duplex",
            },
            "payload": payload,
        }

    def _build_run_task(self) -> dict[str, Any]:
        """Build the ``run-task`` event from the current settings."""
        return self._event(
            "run-task",
            {
                "task_group": "audio",
                "task": "asr",
                "function": "recognition",
                "model": str(self._settings.model),
                "parameters": self._build_parameters(),
                "input": self._build_input(),
            },
        )

    def _build_parameters(self) -> dict[str, Any]:
        """Build the ``run-task`` parameters from the current settings."""
        s = self._settings
        parameters: dict[str, Any] = {
            "format": "pcm",
            "sample_rate": self.sample_rate,
        }

        for f in fields(s):
            if f.name in ("model", "language", "extra") or f.name.startswith("_"):
                continue
            value = getattr(s, f.name)
            if not is_given(value) or value is None:
                continue
            if f.name == "special_word_filter":
                parameters[f.name] = json.dumps(value, ensure_ascii=False)
            else:
                parameters[f.name] = value

        hint = self._language_hint()
        if hint is not None:
            parameters["language_hints"] = [hint]

        return parameters

    def _build_input(self) -> dict[str, Any]:
        """Build the ``run-task`` input object."""
        return {"context": self._context} if self._context else {}

    def _build_finish_task(self) -> dict[str, Any]:
        """Build the ``finish-task`` event for the active session."""
        return self._event("finish-task", {"input": {}})

    def _build_continue_task(self) -> dict[str, Any]:
        """Build the ``continue-task`` event that updates the context."""
        return self._event("continue-task", {"input": self._build_input()})

    def _get_websocket(self):
        """Return the current connection.

        Raises:
            Exception: If no connection is open.
        """
        if self._websocket:
            return self._websocket
        raise Exception("Websocket not connected")
