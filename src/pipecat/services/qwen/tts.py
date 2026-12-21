#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Qwen text-to-speech service implementations.

``QwenTTSService`` uses Bailian's real-time WebSocket API. ``QwenHttpTTSService``
posts one SSE request per sentence and yields that response's PCM before returning.
"""

import asyncio
import base64
import json
import re
import unicodedata
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, Literal

import aiohttp
from loguru import logger
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService, WebsocketTTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.context.word_timestamp_tracker import WordTime
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given

#: PCM rates the WebSocket synthesis API accepts.
_ALLOWED_SAMPLE_RATES = frozenset({8000, 16000, 22050, 24000, 44100, 48000})

#: PCM rates the HTTP SpeechSynthesizer accepts.
_HTTP_SAMPLE_RATES = _ALLOWED_SAMPLE_RATES | {12000}

_HTTP_SYNTHESIS_PATH = "/services/audio/tts/SpeechSynthesizer"

#: One character of a script written without spaces between words.
_UNSPACED_CHAR = re.compile(
    r"[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]"
)

#: Settings sent in ``run-task``. Changing one ends the current session.
_SESSION_SETTINGS = frozenset(
    {"model", "voice", "language", "instruction", "volume", "rate", "pitch"}
)

#: Error codes that mean the request itself is wrong, so retrying it would
#: fail the same way. Matched with ``str.startswith``, so the underscore is
#: part of the prefix.
_ERROR_CATEGORIES = (
    (("AUTH_",), ErrorCategory.AUTHENTICATION),
    (("PERMISSION_",), ErrorCategory.AUTHORIZATION),
    (("UNSUPPORTED_", "INVALID_", "MODEL_"), ErrorCategory.INVALID_REQUEST),
)

_REGION_URL = "wss://{workspace_id}.{region}.maas.aliyuncs.com/api-ws/v1/inference"

#: Seconds to wait for ``task-finished`` when closing a session.
_FINISH_TIMEOUT = 2.0


def offset_word_times(
    words: list[dict[str, Any]],
    *,
    received_ms: float,
    seen: int,
) -> list[WordTime]:
    """Place one sentence's new word times on the session clock.

    Times are milliseconds. ``received_ms`` is the PCM received before this
    sentence. A sentence whose first word starts before that audio, and whose
    last word does not run past it, is sentence-relative: those times move
    forward by ``received_ms``. Times that already continue past that audio
    stay where they are. Only words past ``seen`` are returned.

    Args:
        words: Provider word objects for one sentence, in order.
        received_ms: PCM received before this sentence, in milliseconds.
        seen: How many leading words of this sentence were already returned.

    Returns:
        The new ``(word, start_seconds, end_seconds)`` entries.
    """
    if not words:
        return []

    begins = [int(word["begin_time"]) for word in words]
    ends = [int(word["end_time"]) for word in words]
    offset_ms = received_ms if begins[0] < received_ms and max(ends) <= received_ms else 0
    return [
        (
            str(word["text"]),
            (offset_ms + int(word["begin_time"])) / 1000,
            (offset_ms + int(word["end_time"])) / 1000,
        )
        for word in words[seen:]
    ]


def _error_category(code: str) -> ErrorCategory | None:
    """Map a provider error code to a permanent category, when it is one."""
    return next(
        (category for prefixes, category in _ERROR_CATEGORIES if code.startswith(prefixes)),
        None,
    )


def _single_unspaced_character(text: str) -> bool:
    """Whether ``text`` is one character of a script written without spaces."""
    return len(text) == 1 and _UNSPACED_CHAR.fullmatch(text) is not None


def _original_uses_unspaced_script(original: str) -> bool:
    """Whether ``original`` is written in a script that has no word spaces."""
    return any(_single_unspaced_character(ch) for ch in original)


def _is_timestamp_separator(ch: str) -> bool:
    """Whether ``ch`` is spacing or punctuation in a word-timestamp token."""
    return ch.isspace() or unicodedata.category(ch).startswith("P")


def _copy_timestamp_word(word: dict[str, Any], text: str) -> dict[str, Any]:
    """Copy a provider word object with replacement text."""
    copied = dict(word)
    copied["text"] = text
    return copied


def _timestamp_content(text: str) -> str:
    """Letters, digits, and unspaced characters from a timestamp token."""
    return "".join(ch for ch in text if ch.isalnum() or _single_unspaced_character(ch))


def normalize_timestamp_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split glued punctuation off character timestamps when the sentence is unknown.

    Bailian may attach a mark to a neighbouring character, as in ``、的``,
    ``，那``, or ``成。``. This path drops those leading marks and keeps
    trailing marks. Whole words such as ``你好`` and ``Hello`` stay intact.
    Punctuation-only tokens stay for
    :func:`~pipecat.utils.text.word_timestamp_utils.merge_punct_tokens`.

    Args:
        words: Provider word objects for one sentence, in order.

    Returns:
        Word objects whose ``text`` is ready for timestamp matching.
    """
    return _strip_glued_timestamp_marks(words)


def _sentence_local_timestamp_indices(
    words: list[dict[str, Any]], sentence_index: int
) -> list[dict[str, Any]]:
    """Return word objects whose indices are offsets into the current sentence.

    Later sentences in one synthesis session may number ``begin_index`` and
    ``end_index`` from the start of the turn. When ``sentence_index`` is not 0
    and the first word does not start at 0, every index is shifted back by that
    first ``begin_index``.

    Args:
        words: Provider word objects for one sentence, in order.
        sentence_index: Bailian sentence index for this word list.
    """
    if sentence_index == 0 or not words or "begin_index" not in words[0]:
        return words
    try:
        offset = int(words[0]["begin_index"])
    except (TypeError, ValueError):
        return words
    if offset == 0:
        return words

    rebased: list[dict[str, Any]] = []
    for word in words:
        copied = dict(word)
        try:
            copied["begin_index"] = int(copied["begin_index"]) - offset
            copied["end_index"] = int(copied["end_index"]) - offset
        except (KeyError, TypeError, ValueError):
            return words
        rebased.append(copied)
    return rebased


def _timestamp_indices_usable(words: list[dict[str, Any]], original: str) -> bool:
    """Whether every word names a forward span of ``original``.

    Args:
        words: Provider word objects for one sentence, in order.
        original: Sentence text the indices refer to.
    """
    if not original or not words:
        return False
    previous_end = 0
    for word in words:
        if "begin_index" not in word or "end_index" not in word:
            return False
        try:
            begin = int(word["begin_index"])
            end = int(word["end_index"])
        except (TypeError, ValueError):
            return False
        if begin < previous_end or begin >= end or end > len(original):
            return False
        previous_end = end
    return True


def _restore_timestamp_words_from_original(
    words: list[dict[str, Any]], original: str, start: int = 0
) -> tuple[list[dict[str, Any]], int]:
    """Replace provider token text with the matching span of ``original``.

    Characters between one span and the next stay on the previous token when
    there is one, otherwise on the following token. Separators after the last
    span stay on the last token.

    Args:
        words: Provider word objects whose indices already name spans of ``original``.
        original: Sentence text the indices refer to.
        start: Offset in ``original`` where this word list begins.

    Returns:
        Restored word objects, and the offset in ``original`` after the last
        restored span and its trailing separators.
    """
    restored: list[dict[str, Any]] = []
    last_end = start
    for word in words:
        begin = int(word["begin_index"])
        end = int(word["end_index"])
        gap = original[last_end:begin]
        text = original[begin:end]
        if gap and restored:
            previous = restored[-1]
            restored[-1] = _copy_timestamp_word(previous, str(previous.get("text", "")) + gap)
            restored.append(_copy_timestamp_word(word, text))
        elif gap:
            restored.append(_copy_timestamp_word(word, gap + text))
        else:
            restored.append(_copy_timestamp_word(word, text))
        last_end = end
    cursor = last_end
    if restored and last_end < len(original):
        pos = last_end
        while pos < len(original) and _is_timestamp_separator(original[pos]):
            pos += 1
        suffix = original[last_end:pos]
        if suffix:
            last = restored[-1]
            restored[-1] = _copy_timestamp_word(last, str(last.get("text", "")) + suffix)
        cursor = pos
    return restored, cursor


def _align_timestamp_words(
    words: list[dict[str, Any]], original: str, start: int = 0
) -> tuple[list[dict[str, Any]], int]:
    """Rebuild token text from ``original``, keeping provider timings."""
    normalized: list[dict[str, Any]] = []
    pos = start
    for word in words:
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        content = _timestamp_content(text)
        if not content:
            normalized.append(_copy_timestamp_word(word, text))
            while pos < len(original) and _is_timestamp_separator(original[pos]):
                pos += 1
            continue

        idx = original.find(content, pos)
        if idx < 0:
            normalized.extend(_strip_glued_timestamp_marks([word]))
            continue

        prefix = original[pos:idx]
        if prefix and normalized:
            previous = normalized[-1]
            normalized[-1] = _copy_timestamp_word(previous, str(previous.get("text", "")) + prefix)
            normalized.append(_copy_timestamp_word(word, content))
        elif prefix:
            normalized.append(_copy_timestamp_word(word, prefix + content))
        else:
            normalized.append(_copy_timestamp_word(word, content))
        pos = idx + len(content)
    if not normalized:
        return normalized, start
    suffix_start = pos
    while pos < len(original) and _is_timestamp_separator(original[pos]):
        pos += 1
    suffix = original[suffix_start:pos]
    if suffix:
        last = normalized[-1]
        normalized[-1] = _copy_timestamp_word(last, str(last.get("text", "")) + suffix)
    return normalized, pos


def _strip_glued_timestamp_marks(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop leading marks and keep trailing marks when the sentence is unknown."""
    normalized: list[dict[str, Any]] = []
    for word in words:
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        if all(_is_timestamp_separator(ch) for ch in text):
            normalized.append(_copy_timestamp_word(word, text))
            continue

        unspaced = [ch for ch in text if _single_unspaced_character(ch)]
        other_alnum = any(ch.isalnum() and not _single_unspaced_character(ch) for ch in text)
        if other_alnum or not unspaced:
            normalized.append(_copy_timestamp_word(word, text))
            continue

        leading_end = 0
        while leading_end < len(text) and _is_timestamp_separator(text[leading_end]):
            leading_end += 1
        rest = text[leading_end:]
        trailing_start = len(rest)
        while trailing_start > 0 and _is_timestamp_separator(rest[trailing_start - 1]):
            trailing_start -= 1
        trailing = rest[trailing_start:]
        body = rest[:trailing_start]
        if not body:
            continue

        pieces: list[str] = []
        buf = ""
        seps = ""
        for ch in body:
            if _is_timestamp_separator(ch):
                seps += ch
                continue
            if seps and buf:
                pieces.append(buf + seps)
                buf = ch
                seps = ""
            else:
                buf += ch
                seps = ""
        if buf:
            pieces.append(buf)

        if len(pieces) == 1 and len([ch for ch in pieces[0] if _single_unspaced_character(ch)]) > 1:
            normalized.append(_copy_timestamp_word(word, body + trailing))
            continue

        if pieces:
            pieces[-1] = pieces[-1] + trailing
        for piece in pieces:
            normalized.append(_copy_timestamp_word(word, piece))
    return normalized


def _language_hint_value(language: Language | str | None | NotGiven) -> str | None:
    """The ``language_hints`` entry for a stored language, if one is sent.

    An empty value, Mandarin, and English omit the field. Any other value is
    sent unchanged, including a dialect code such as ``zh-sh``.
    """
    if not is_given(language) or language is None:
        return None
    if isinstance(language, Language):
        if language in (Language.ZH, Language.EN):
            return None
        return language.value
    text = str(language).strip()
    if not text or text.lower() in {"zh", "en"}:
        return None
    return text


@dataclass
class _Session:
    """One ``run-task`` through ``task-finished`` cycle.

    Parameters:
        context_id: Audio context this session plays into.
        started: Whether ``task-started`` has been received.
        finish_requested: Whether the turn has asked the session to close.
        finish_sent: Whether ``finish-task`` has been queued.
        cancel: Whether closing the session sends the cancel directive.
        pending: Sentences held until ``task-started``, then sent in order.
        received_audio_ms: PCM received for this session, in milliseconds.
        sentence_offset_ms: PCM received before the sentence being timed.
            Snapshotted at the previous ``sentence-end``. The first sentence
            uses 0.
        seen_words: How many words of each sentence index have been returned.
        sentence_base_ms: Received-audio offset frozen for each sentence index
            the first time that sentence's words arrive.
        sentence_texts: Sentences sent for synthesis, in order. Word timestamps
            use the matching sentence to restore punctuation.
    """

    context_id: str
    started: bool = False
    finish_requested: bool = False
    finish_sent: bool = False
    cancel: bool = False
    pending: list[str] = field(default_factory=list)
    received_audio_ms: float = 0
    sentence_offset_ms: float = 0
    seen_words: dict[int, int] = field(default_factory=dict)
    sentence_base_ms: dict[int, float] = field(default_factory=dict)
    sentence_texts: list[str] = field(default_factory=list)


@dataclass
class _QueuedTurn:
    """Text for the next session, waiting until the current one finishes.

    Parameters:
        context_id: Audio context the waiting turn will play into.
        texts: Sentences to send once the next session starts.
        finish: Whether that session should close after those sentences.
    """

    context_id: str
    texts: list[str] = field(default_factory=list)
    finish: bool = False


@dataclass
class _Outbound:
    """One event to send after the session lock is released.

    Parameters:
        event: JSON event to send to the provider.
        usage_text: Sentence counted toward TTS usage once the event is sent.
            None when the event does not synthesize a sentence.
    """

    event: dict[str, Any]
    usage_text: str | None = None


@dataclass
class _Deferred:
    """Audio-context work and an error to apply without holding the session lock.

    Parameters:
        context_id: Audio context the work applies to, when there is one.
        audio: PCM to append to that context.
        words: Word times to record for that context.
        by_character: Whether those words should be assembled without extra spaces.
        stop: Whether to append a stop frame to the context.
        remove: Whether to remove the context after the other work.
        error: Error text to report, when the event failed.
        category: Permanent error category for ``error``, when it has one.
    """

    context_id: str | None = None
    audio: bytes | None = None
    words: list[WordTime] | None = None
    by_character: bool = False
    stop: bool = False
    remove: bool = False
    error: str | None = None
    category: ErrorCategory | None = None


@dataclass
class QwenTTSSettings(TTSSettings):
    """Synthesis settings for Qwen text-to-speech.

    :class:`QwenTTSService` and :class:`QwenHttpTTSService` both send these
    fields. ``model``, ``voice``, and ``language`` come from
    :class:`~pipecat.services.settings.TTSSettings`. ``language`` is sent as
    the provider's ``language_hints`` list. An empty value, Mandarin (``zh``),
    and English (``en``) omit that field. Any other value is sent unchanged,
    including a dialect code such as ``zh-sh``.

    Parameters:
        instruction: Natural-language direction for emotion or style. Empty
            leaves the voice's own delivery.
        volume: Loudness from 0 to 100. The provider default is 50.
        rate: Speech rate from 0.5 to 2.0. 1.0 is the voice's own pace.
        pitch: Pitch from 0.5 to 2.0. 1.0 is the voice's own pitch.
    """

    instruction: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    volume: int | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    rate: float | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    pitch: float | NotGiven = field(default_factory=lambda: NOT_GIVEN)


def _default_tts_settings() -> QwenTTSSettings:
    """The synthesis settings both Qwen TTS services start with."""
    return QwenTTSSettings(
        model="qwen-audio-3.1-tts-flash",
        voice="longanhuan_v3.1",
        language=None,
        instruction=None,
        volume=50,
        rate=1.0,
        pitch=1.0,
    )


class QwenTTSService(WebsocketTTSService):
    """Text-to-speech service using Bailian's real-time Qwen-Audio-TTS API.

    One bot turn is one provider session. ``run-task`` opens the session when
    the first sentence arrives, each aggregated sentence is a ``continue-task``,
    and ``finish-task`` closes it. Changing a :class:`QwenTTSSettings` field
    lets the current session finish, then opens the next one with the new
    values. The WebSocket stays up for the life of the
    service; the next turn uses a new ``task_id`` on that same socket. Internal
    state uses *session* for one synthesis, since "task" in pipecat is an
    asyncio task. Protocol fields keep the provider's ``task`` wording
    (``task_id``, ``run-task``).

    The connection carries one session at a time. A
    :class:`~pipecat.frames.frames.TTSSpeakFrame` that arrives while the
    session is still accepting text is reported as an error and is not
    synthesized. A speak frame between turns opens its own session. An
    interruption finishes the session with a cancel directive and leaves the
    WebSocket open.

    Word timestamps are queued with the audio, so the assistant context keeps
    the words that were played. The service requires a Bailian workspace ID.
    The endpoint is
    ``wss://{workspace_id}.{region}.maas.aliyuncs.com/api-ws/v1/inference``.

    Example::

        tts = QwenTTSService(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            workspace_id=os.getenv("DASHSCOPE_WORKSPACE_ID"),
            settings=QwenTTSService.Settings(
                model="qwen-audio-3.1-tts-flash",
                voice="longanhuan_v3.1",
                language="zh-sh",
            ),
        )
    """

    Settings = QwenTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        workspace_id: str,
        region: Literal["cn-beijing", "ap-southeast-1", "eu-central-1"] = "cn-beijing",
        ws_url: str | None = None,
        sample_rate: int | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Qwen TTS service.

        Args:
            api_key: Bailian API key.
            workspace_id: Bailian workspace ID, used as the endpoint's
                subdomain.
            region: Bailian region.
            ws_url: Complete WebSocket URL. Overrides ``workspace_id`` and
                ``region`` when set.
            sample_rate: Output sample rate in Hz. If None, uses the pipeline
                sample rate. Must be one of 8000, 16000, 22050, 24000, 44100,
                or 48000.
            settings: Runtime-updatable settings.
            **kwargs: Additional arguments passed to
                :class:`~pipecat.services.tts_service.WebsocketTTSService`.
        """
        default_settings = _default_tts_settings()
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            push_text_frames=False,
            push_start_frame=True,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._workspace_id = workspace_id
        self._region = region
        self._ws_url = ws_url

        # Guards session state only. WebSocket sends happen after it is
        # released: the receive loop has to read while a send is in progress.
        self._lock = asyncio.Lock()
        self._outbound: list[_Outbound] = []
        self._draining = False
        self._task_id: str | None = None
        self._session: _Session | None = None
        self._queued: _QueuedTurn | None = None
        self._session_finished = asyncio.Event()
        self._receive_task: asyncio.Task | None = None

    def can_generate_metrics(self) -> bool:
        """Whether the service generates processing metrics.

        Returns:
            True, as the service reports TTS TTFB and usage.
        """
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a pipecat language to the provider language code.

        Args:
            language: The language to convert.

        Returns:
            The language code. An empty value, Mandarin, and English still omit
            ``language_hints``; that choice is made when the request is built.
        """
        return language.value

    async def start(self, frame: StartFrame):
        """Start the service and open the WebSocket.

        Args:
            frame: The start frame.
        """
        await super().start(frame)
        if self.sample_rate not in _ALLOWED_SAMPLE_RATES:
            await self.push_error(
                f"{self}: sample rate {self.sample_rate} Hz is not supported",
                category=ErrorCategory.INVALID_REQUEST,
            )
            return
        await self._connect()

    async def _connect(self):
        """Open the WebSocket and start the receive loop."""
        await super()._connect()
        await self._connect_websocket()
        if self._websocket and not self._receive_task:
            self._receive_task = self.create_task(
                self._receive_task_handler(self._report_error), name="receive"
            )

    async def _disconnect(self):
        """Finish the open session, then close the WebSocket."""
        await super()._disconnect()
        await self._finish_for_disconnect()

        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

        await self._disconnect_websocket()

    async def _connect_websocket(self):
        """Open the WebSocket. A session starts with the first sentence."""
        if self._websocket and self._websocket.state is State.OPEN:
            return

        logger.debug(f"{self}: connecting to {self._build_ws_url()}")
        try:
            self._websocket = await self._websocket_connect(
                self._build_ws_url(),
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
            )
            await self._call_event_handler("on_connected")
        except Exception as e:
            self._websocket = None
            await self.push_error(f"{self}: unable to connect: {e}", exception=e)

    async def _disconnect_websocket(self):
        """Close the WebSocket."""
        try:
            if self._websocket:
                logger.debug(f"{self}: disconnecting from Qwen")
                await self._websocket.close()
        except Exception as e:
            await self.push_error(f"{self}: error closing websocket: {e}", exception=e)
        finally:
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    async def _receive_messages(self):
        """Receive synthesis events until the connection closes."""
        websocket = self._websocket
        if websocket is None:
            return
        try:
            async for message in websocket:
                await self._process_message(message)
        finally:
            if self._websocket is websocket:
                async with self._lock:
                    deferred = self._forget_session()
                await self._apply(deferred)

    async def _process_message(self, message: str | bytes):
        """Dispatch one server event or audio frame.

        Args:
            message: A binary PCM frame, or a JSON event.
        """
        if isinstance(message, bytes):
            async with self._lock:
                deferred = self._plan_audio(message)
            await self._apply(deferred)
            return

        try:
            data = json.loads(message)
        except (json.JSONDecodeError, TypeError, UnicodeDecodeError):
            logger.warning(f"{self}: received a non-JSON message: {message!r}")
            return
        if not isinstance(data, dict):
            logger.warning(f"{self}: received an unexpected message: {data!r}")
            return

        async with self._lock:
            deferred = self._on_event(data)
        await self._apply(deferred)
        await self._flush_outbound()

    def _plan_audio(self, audio: bytes) -> _Deferred:
        """Take a PCM frame for the open session, if it is still playing."""
        session = self._session
        if not session or session.cancel or not audio:
            return _Deferred()
        # 16-bit mono: two bytes per sample.
        session.received_audio_ms += len(audio) * 1000 / (self.sample_rate * 2)
        if not self.audio_context_available(session.context_id):
            return _Deferred()
        return _Deferred(context_id=session.context_id, audio=audio)

    def _on_event(self, data: dict[str, Any]) -> _Deferred:
        """Update session state for one JSON event and queue any reply."""
        header = data.get("header") or {}
        event = header.get("event")
        if self._session and header.get("task_id") not in (None, self._task_id):
            return _Deferred()
        if event == "task-started":
            self._on_task_started()
            return _Deferred()
        if event == "result-generated":
            return self._plan_words(data.get("payload") or {})
        if event == "task-finished":
            return self._on_task_finished()
        if event == "task-failed":
            return self._on_task_failed(data)
        logger.trace(f"{self}: ignoring event {event!r}")
        return _Deferred()

    def _on_task_started(self):
        """Send queued sentences, then finish the session if it was already closed."""
        session = self._session
        if session is None or session.started:
            return
        session.started = True
        if session.cancel:
            session.pending.clear()
            session.finish_requested = True
            self._maybe_queue_finish()
            return
        self._drain_pending()

    def _on_task_finished(self) -> _Deferred:
        """Close the session's audio context and start a session that was waiting."""
        session = self._session
        self._session = None
        self._task_id = None
        self._session_finished.set()
        deferred = _Deferred()
        if session and self.audio_context_available(session.context_id):
            deferred = _Deferred(context_id=session.context_id, stop=True, remove=True)

        queued = self._queued
        self._queued = None
        if queued and queued.texts:
            self._open_session(queued.context_id)
            if self._session:
                self._session.pending.extend(queued.texts)
                self._session.finish_requested = queued.finish
        return deferred

    def _plan_words(self, payload: dict[str, Any]) -> _Deferred:
        """Record word timestamps from a ``sentence-end`` event."""
        session = self._session
        if not session or session.cancel:
            return _Deferred()
        output = payload.get("output") or {}
        if output.get("type") != "sentence-end":
            return _Deferred()
        sentence = output.get("sentence") or {}
        words = sentence.get("words") or []
        if not words:
            return _Deferred()
        index = int(sentence.get("index") or 0)
        words = _sentence_local_timestamp_indices(words, index)
        base = session.sentence_base_ms.get(index)
        if base is None:
            base = session.sentence_offset_ms
            session.sentence_base_ms[index] = base
        seen = session.seen_words.get(index, 0)
        original = str(output.get("original_text") or "")
        if not original and index < len(session.sentence_texts):
            original = session.sentence_texts[index]
        if original and _timestamp_indices_usable(words, original):
            prefix, cursor = _restore_timestamp_words_from_original(words[:seen], original)
            incoming, _ = _restore_timestamp_words_from_original(words[seen:], original, cursor)
            normalized = prefix + incoming
            seen_normalized = len(prefix)
        elif original:
            prefix, cursor = _align_timestamp_words(words[:seen], original)
            incoming, _ = _align_timestamp_words(words[seen:], original, cursor)
            normalized = prefix + incoming
            seen_normalized = len(prefix)
        else:
            normalized = normalize_timestamp_words(words)
            seen_normalized = len(normalize_timestamp_words(words[:seen]))
        times = offset_word_times(normalized, received_ms=base, seen=seen_normalized)
        session.seen_words[index] = len(words)
        session.sentence_offset_ms = session.received_audio_ms
        if not times:
            return _Deferred()
        return _Deferred(
            context_id=session.context_id,
            words=times,
            by_character=self._timestamps_by_character(normalized)
            or _original_uses_unspaced_script(original),
        )

    def _on_task_failed(self, data: dict[str, Any]) -> _Deferred:
        """Report a failed session and forget it, leaving the WebSocket open.

        Args:
            data: The full ``task-failed`` event.
        """
        header = data.get("header") or {}
        payload = data.get("payload") or {}
        code = str(header.get("error_code") or payload.get("error_code") or "UNKNOWN")
        message = str(
            header.get("error_message") or payload.get("error_message") or "TTS session failed"
        )
        deferred = self._forget_session()
        deferred.error = f"{self}: TTS session failed ({code}): {message}"
        deferred.category = _error_category(code)
        return deferred

    def _forget_session(self) -> _Deferred:
        """Forget the open session and stop waiting for its audio."""
        session = self._session
        self._session = None
        self._task_id = None
        self._queued = None
        self._session_finished.set()
        if session and self.audio_context_available(session.context_id):
            return _Deferred(context_id=session.context_id, remove=True)
        return _Deferred()

    async def _apply(self, deferred: _Deferred):
        """Play queued audio and words, and report an error, outside the lock."""
        if deferred.audio and deferred.context_id:
            await self.append_to_audio_context(
                deferred.context_id,
                TTSAudioRawFrame(
                    audio=deferred.audio,
                    sample_rate=self.sample_rate,
                    num_channels=1,
                    context_id=deferred.context_id,
                ),
            )
        if deferred.words and deferred.context_id:
            await self.add_word_timestamps(
                deferred.words,
                deferred.context_id,
                includes_inter_frame_spaces=True if deferred.by_character else None,
                pre_merge_tokens=deferred.by_character,
            )
        if deferred.stop and deferred.context_id:
            await self.append_to_audio_context(
                deferred.context_id, TTSStoppedFrame(context_id=deferred.context_id)
            )
        if deferred.remove and deferred.context_id:
            await self.remove_audio_context(deferred.context_id)
        if deferred.error:
            await self.push_error(deferred.error, category=deferred.category)

    async def flush_audio(self, context_id: str | None = None):
        """Finish the session for this turn once its sentences have been sent.

        Args:
            context_id: The turn context to finish. If None, uses the active
                context.
        """
        async with self._lock:
            self._plan_flush(context_id)
        await self._flush_outbound()

    def _plan_flush(self, context_id: str | None):
        """Mark a session finished and queue ``finish-task`` when it can be sent."""
        target = context_id or (self._session.context_id if self._session else None)
        if target is None:
            return
        if self._session and self._session.context_id == target:
            self._session.finish_requested = True
            self._maybe_queue_finish()
        elif self._queued and self._queued.context_id == target:
            self._queued.finish = True

    async def on_audio_context_interrupted(self, context_id: str):
        """Cancel the session for an interrupted turn.

        The WebSocket stays open. The next turn uses a new ``task_id``.

        Args:
            context_id: The audio context that was interrupted.
        """
        async with self._lock:
            self._plan_interrupt(context_id)
        await self._flush_outbound()

    def _plan_interrupt(self, context_id: str):
        """Queue a cancel for the interrupted session, if it is still open."""
        if self._queued and self._queued.context_id == context_id:
            self._queued = None
        session = self._session
        if session is None or session.context_id != context_id or session.finish_sent:
            return
        session.cancel = True
        session.finish_requested = True
        session.pending.clear()
        if session.started:
            session.finish_sent = True
            self._outbound.append(_Outbound(self._build_finish_task(cancel=True)))

    async def _update_settings(self, delta: Settings) -> dict[str, Any]:
        """Apply settings, finishing the session when a run-task field changes.

        The sentences already queued keep the previous session. Later
        sentences open a new one with the updated values.

        Args:
            delta: The settings delta to apply.

        Returns:
            The changed fields, mapped to their previous values.
        """
        changed = await super()._update_settings(delta)
        if not changed.keys() & _SESSION_SETTINGS:
            return changed

        if self._turn_context_id:
            await self._push_sequencer_frames(
                await self._aggregated_frame_sequencer.finalize(self._turn_context_id),
                self._turn_context_id,
            )
        if self._turn_context_id and self.audio_context_available(self._turn_context_id):
            await self.flush_audio(context_id=self._turn_context_id)
        if self._turn_context_id:
            self._turn_context_id = None
            self._turn_context_id = self.create_context_id()
        return changed

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Send one sentence to the turn's session.

        The socket is the one :meth:`start` opened. This method only queues a
        ``continue-task``.

        Args:
            text: The sentence to synthesize.
            context_id: The turn's audio context.

        Yields:
            ``None``. Audio arrives on the receive loop.
        """
        try:
            async with self._lock:
                deferred = self._plan_text(text, context_id)
            await self._apply(deferred)
            await self._flush_outbound()
        except Exception as e:
            yield ErrorFrame(error=f"{self}: failed to send text: {e}", exception=e)
            return
        yield None

    def _plan_text(self, text: str, context_id: str) -> _Deferred:
        """Queue or send a sentence, refusing a second session that is still open."""
        if not self.is_usable or self.sample_rate not in _ALLOWED_SAMPLE_RATES:
            return _Deferred()
        if not self._websocket or self._websocket.state is not State.OPEN:
            return _Deferred(error=f"{self}: websocket is not connected")
        if self._session is None:
            if self._queued is not None:
                return self._enqueue_next(context_id, text)
            self._open_session(context_id)

        session = self._session
        if session and session.context_id == context_id and not session.finish_requested:
            if session.started and not session.finish_sent:
                self._queue_continue(text)
            else:
                session.pending.append(text)
            return _Deferred()
        if session and (session.finish_requested or session.finish_sent):
            return self._enqueue_next(context_id, text)
        if self._queued and self._queued.context_id == context_id:
            self._queued.texts.append(text)
            return _Deferred()
        return _Deferred(
            error=f"{self}: a synthesis session is already open",
            context_id=context_id,
            remove=True,
        )

    def _enqueue_next(self, context_id: str, text: str) -> _Deferred:
        """Hold a sentence for the session that starts after the current one."""
        if self._queued is None:
            self._queued = _QueuedTurn(context_id=context_id)
        if self._queued.context_id != context_id:
            return _Deferred(
                error=f"{self}: a synthesis session is already open",
                context_id=context_id,
                remove=True,
            )
        self._queued.texts.append(text)
        return _Deferred()

    def _open_session(self, context_id: str):
        """Open a session for a turn. Text waits until ``task-started``."""
        self._session_finished.clear()
        self._task_id = str(uuid.uuid4())
        self._session = _Session(context_id=context_id)
        self._outbound.append(_Outbound(self._build_run_task()))

    def _queue_continue(self, text: str):
        """Queue one sentence and count it toward usage once it is sent."""
        if self._session is not None:
            self._session.sentence_texts.append(text)
        self._outbound.append(
            _Outbound(self._event("continue-task", {"input": {"text": text}}), usage_text=text)
        )

    def _drain_pending(self):
        """Send text waiting on the session, then finish it when it is ready to close."""
        session = self._session
        if session is None:
            return
        pending = session.pending
        session.pending = []
        for text in pending:
            self._queue_continue(text)
        self._maybe_queue_finish()

    def _maybe_queue_finish(self):
        """Queue finish-task once the session is started and its queue is empty."""
        session = self._session
        if (
            session is None
            or not session.finish_requested
            or session.finish_sent
            or not session.started
            or session.pending
        ):
            return
        session.finish_sent = True
        self._outbound.append(_Outbound(self._build_finish_task(cancel=session.cancel)))

    async def _finish_for_disconnect(self):
        """Finish an open session before the socket closes."""
        async with self._lock:
            waiting = self._plan_disconnect()
        await self._flush_outbound()
        if waiting:
            try:
                await asyncio.wait_for(self._session_finished.wait(), timeout=_FINISH_TIMEOUT)
            except TimeoutError:
                logger.warning(f"{self}: timed out waiting for the TTS session to finish")

    def _plan_disconnect(self) -> bool:
        """Queue a finish for the open session. Return whether to wait for it."""
        session = self._session
        if session is None or session.finish_sent:
            return False
        session.finish_requested = True
        if session.started:
            self._drain_pending()
        else:
            self._maybe_queue_finish()
        return session.finish_sent

    async def _flush_outbound(self):
        """Send queued events in order, without holding the session lock."""
        async with self._lock:
            if self._draining:
                return
            self._draining = True
        try:
            while True:
                async with self._lock:
                    if not self._outbound:
                        break
                    batch = self._outbound
                    self._outbound = []
                for item in batch:
                    await self._send(item.event)
                    if item.usage_text is not None:
                        await self.start_tts_usage_metrics(item.usage_text)
        finally:
            async with self._lock:
                self._draining = False
                pending = bool(self._outbound)
        if pending:
            await self._flush_outbound()

    async def _send(self, event: dict[str, Any]):
        """Send one JSON event on the open WebSocket."""
        websocket = self._websocket
        if websocket is None or websocket.state is not State.OPEN:
            return
        try:
            await websocket.send(json.dumps(event))
        except Exception as e:
            await self.push_error(f"{self}: failed to send event: {e}", exception=e)

    def _timestamps_by_character(self, words: list[dict[str, Any]]) -> bool:
        """Whether these tokens are timed one character at a time.

        True when every meaningful token is one character of a script written
        without spaces. A token that is punctuation only is ignored. Trailing
        or leading marks on a single character still count as that character.
        A token that holds more than one character makes this false.
        """
        tokens = []
        for word in words:
            text = str(word.get("text", "")).strip()
            content = _timestamp_content(text)
            if content:
                tokens.append(content)
        return bool(tokens) and all(_single_unspaced_character(token) for token in tokens)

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
        parameters: dict[str, Any] = {
            "text_type": "PlainText",
            "voice": self._settings.voice,
            "format": "pcm",
            "sample_rate": self.sample_rate,
            "volume": self._settings.volume,
            "rate": self._settings.rate,
            "pitch": self._settings.pitch,
            "word_timestamp_enabled": True,
        }
        hint = _language_hint_value(self._settings.language)
        if hint is not None:
            parameters["language_hints"] = [hint]
        instruction = self._settings.instruction
        if is_given(instruction) and instruction:
            parameters["instruction"] = instruction
        return self._event(
            "run-task",
            {
                "task_group": "audio",
                "task": "tts",
                "function": "SpeechSynthesizer",
                "model": str(self._settings.model),
                "parameters": parameters,
                "input": {},
            },
        )

    def _build_finish_task(self, *, cancel: bool = False) -> dict[str, Any]:
        """Build the ``finish-task`` event for the active session.

        Args:
            cancel: When True, the provider stops the session without further
                audio.
        """
        return self._event("finish-task", {"input": {"directive": "cancel"} if cancel else {}})


def _pcm_from_sse_event(raw: str) -> tuple[bytes | None, bool]:
    """Return one event's PCM and whether the synthesis stream has stopped."""
    data_lines = [line[5:].lstrip() for line in raw.split("\n") if line.startswith("data:")]
    if not data_lines:
        return None, False
    try:
        data = json.loads("\n".join(data_lines))
    except json.JSONDecodeError:
        return None, False
    if not isinstance(data, dict):
        return None, False
    output = data.get("output")
    output = output if isinstance(output, dict) else {}
    audio = output.get("audio")
    audio = audio if isinstance(audio, dict) else {}
    encoded = audio.get("data") or ""
    pcm = base64.b64decode(encoded) if encoded else b""
    return (pcm or None), output.get("finish_reason") == "stop"


async def _pcm_chunks(response: aiohttp.ClientResponse) -> AsyncGenerator[bytes, None]:
    """Yield PCM from an SSE body.

    The body has to include an event whose ``finish_reason`` is ``stop``.
    A body that ends without one raises ``RuntimeError``.
    """
    buffer = ""
    async for chunk in response.content:
        buffer += chunk.decode("utf-8", errors="replace").replace("\r\n", "\n")
        while "\n\n" in buffer:
            raw, buffer = buffer.split("\n\n", 1)
            pcm, stopped = _pcm_from_sse_event(raw)
            if pcm:
                yield pcm
            if stopped:
                return
    pcm, stopped = _pcm_from_sse_event(buffer)
    if pcm:
        yield pcm
    if not stopped:
        raise RuntimeError("speech synthesis ended before finish_reason stop")


class QwenHttpTTSService(TTSService):
    """Text-to-speech through Bailian's non-realtime Qwen-Audio-TTS HTTP API.

    :meth:`run_tts` posts one Server-Sent Events request and yields each PCM
    chunk from that response before it returns. The endpoint is
    ``https://{workspace_id}.{region}.maas.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer``.

    Settings are :class:`QwenTTSSettings`. ``language`` is sent as
    ``language_hints``, with the same omissions as :class:`QwenTTSService`.
    """

    Settings = QwenTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        workspace_id: str,
        region: Literal["cn-beijing", "ap-southeast-1", "eu-central-1"] = "cn-beijing",
        aiohttp_session: aiohttp.ClientSession | None = None,
        sample_rate: int | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Qwen HTTP TTS service.

        Args:
            api_key: Bailian API key. The key must belong to ``region``.
            workspace_id: Bailian workspace ID, used as the endpoint's subdomain.
            region: Bailian region. Defaults to ``cn-beijing``.
            aiohttp_session: Shared aiohttp session. When omitted, the service
                creates and owns its own session.
            sample_rate: Output sample rate in Hz. If None, uses the pipeline
                sample rate. Must be one of 8000, 12000, 16000, 22050, 24000,
                44100, or 48000.
            settings: Runtime-updatable settings.
            **kwargs: Additional arguments passed to
                :class:`~pipecat.services.tts_service.TTSService`.
        """
        default_settings = _default_tts_settings()
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._workspace_id = workspace_id
        self._region = region
        self._session = aiohttp_session
        self._owns_session = aiohttp_session is None

    def can_generate_metrics(self) -> bool:
        """Whether the service generates processing metrics.

        Returns:
            True, as the service reports TTS usage.
        """
        return True

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Synthesize one sentence and yield its PCM before returning.

        Args:
            text: The sentence to synthesize.
            context_id: The audio context the frames belong to.

        Yields:
            PCM frames for the sentence, or an error frame when the request fails.
        """
        if self.sample_rate not in _HTTP_SAMPLE_RATES:
            yield ErrorFrame(error=f"{self}: sample rate {self.sample_rate} Hz is not supported")
            return
        try:
            session = self._session_or_create()
            async with session.post(
                self._synthesis_url(),
                json=self._request_body(text),
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "X-DashScope-SSE": "enable",
                },
            ) as response:
                if response.status != 200:
                    message = await response.text()
                    yield ErrorFrame(
                        error=f"{self}: speech synthesis error ({response.status}): {message}"
                    )
                    return
                async for pcm in _pcm_chunks(response):
                    yield TTSAudioRawFrame(
                        audio=pcm,
                        sample_rate=self.sample_rate,
                        num_channels=1,
                        context_id=context_id,
                    )
            await self.start_tts_usage_metrics(text)
        except Exception as e:
            yield ErrorFrame(error=f"{self}: speech synthesis error: {e}", exception=e)

    async def cleanup(self):
        """Close the internal aiohttp session at teardown."""
        await super().cleanup()
        await self._close_session()

    def _synthesis_url(self) -> str:
        """The SpeechSynthesizer URL for the configured workspace and region."""
        return (
            f"https://{self._workspace_id}.{self._region}.maas.aliyuncs.com/api/v1"
            f"{_HTTP_SYNTHESIS_PATH}"
        )

    def _request_body(self, text: str) -> dict[str, Any]:
        """The JSON body for one sentence."""
        speech: dict[str, Any] = {
            "text": text,
            "voice": self._settings.voice,
            "format": "pcm",
            "sample_rate": self.sample_rate,
            "volume": self._settings.volume,
            "rate": self._settings.rate,
            "pitch": self._settings.pitch,
        }
        hint = _language_hint_value(self._settings.language)
        if hint is not None:
            speech["language_hints"] = [hint]
        instruction = self._settings.instruction
        if is_given(instruction) and instruction:
            speech["instruction"] = instruction
        return {"model": str(self._settings.model), "input": speech}

    def _session_or_create(self) -> aiohttp.ClientSession:
        """Return the shared session, creating one when the service owns it."""
        if self._session is None:
            self._session = aiohttp.ClientSession()
        return self._session

    async def _close_session(self):
        if not self._owns_session or self._session is None:
            return
        try:
            if not self._session.closed:
                await self._session.close()
        except Exception:
            pass
        finally:
            self._session = None
