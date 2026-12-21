#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Qwen real-time text-to-speech service."""

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

import pytest
from loguru import logger
from websockets.asyncio.server import serve

from pipecat.frames.frames import (
    ErrorFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.qwen.tts import QwenTTSService, offset_word_times
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.string import TextPartForConcatenation, concatenate_aggregated_text
from pipecat.utils.time import seconds_to_nanoseconds


def _sentence_end(
    task_id: str,
    words: list[dict[str, Any]],
    *,
    index: int,
    original_text: str | None = None,
) -> dict[str, Any]:
    """Build a sentence-end event carrying word timestamps."""
    output: dict[str, Any] = {
        "type": "sentence-end",
        "sentence": {"index": index, "words": words},
    }
    if original_text is not None:
        output["original_text"] = original_text
    return {
        "header": {"task_id": task_id, "event": "result-generated"},
        "payload": {"output": output},
    }


def _word(
    text: str,
    begin: int,
    end: int,
    *,
    begin_index: int = 0,
    end_index: int = 1,
) -> dict[str, Any]:
    return {
        "text": text,
        "begin_time": begin,
        "end_time": end,
        "begin_index": begin_index,
        "end_index": end_index,
    }


def _spoken(frames) -> str:
    """Assemble spoken text the way the assistant context would."""
    parts = [
        TextPartForConcatenation(
            frame.text, includes_inter_part_spaces=frame.includes_inter_frame_spaces
        )
        for frame in frames
        if isinstance(frame, TTSTextFrame)
    ]
    return concatenate_aggregated_text(parts)


def _text_frames(frames) -> list[TTSTextFrame]:
    return [frame for frame in frames if isinstance(frame, TTSTextFrame)]


def _pts(frames, needle: str) -> int:
    """PTS of the spoken frame that contains ``needle``."""
    matches = [frame for frame in _text_frames(frames) if needle in frame.text]
    assert matches, f"no spoken text containing {needle!r}"
    assert matches[0].pts is not None
    return matches[0].pts


@dataclass
class _FakeBailian:
    """Local fake of the Bailian Qwen-Audio-TTS WebSocket API."""

    send_started: bool = True
    start_delay: float = 0.0
    #: When set, the first run-task is answered with task-failed and the socket
    #: is left open so a test can see whether the client closes it.
    fail_code: str | None = None
    #: One scripted reply per continue-task, in order. Each reply is a list of
    #: JSON events or raw audio bytes.
    replies: list[list[dict[str, Any] | bytes]] = field(default_factory=list)
    connections: list[dict[str, Any]] = field(default_factory=list)
    failed: bool = field(default=False, init=False)

    async def handle(self, websocket):
        """Answer run-task, script continue-task audio, and finish the session."""
        connection: dict[str, Any] = {
            "messages": [],
            "run_tasks": [],
            "closed_after_failure": False,
        }
        self.connections.append(connection)
        reply_index = 0

        async for message in websocket:
            if isinstance(message, bytes):
                continue
            data = json.loads(message)
            action = data["header"]["action"]
            task_id = data["header"]["task_id"]
            connection["messages"].append(data)

            if action == "run-task":
                connection["run_tasks"].append(data)
                if self.start_delay:
                    await asyncio.sleep(self.start_delay)
                if self.send_started:
                    await websocket.send(
                        json.dumps(
                            {
                                "header": {"task_id": task_id, "event": "task-started"},
                                "payload": {},
                            }
                        )
                    )
                if self.fail_code and not self.failed:
                    self.failed = True
                    await websocket.send(
                        json.dumps(
                            {
                                "header": {
                                    "task_id": task_id,
                                    "event": "task-failed",
                                    "error_code": self.fail_code,
                                    "error_message": self.fail_code,
                                },
                                "payload": {},
                            }
                        )
                    )
                    # The server leaves the socket up. A client that closes it
                    # on task-failed is visible here before the pipeline ends.
                    try:
                        await asyncio.wait_for(websocket.wait_closed(), timeout=0.3)
                        connection["closed_after_failure"] = True
                    except TimeoutError:
                        connection["closed_after_failure"] = False
            elif action == "continue-task":
                reply = self.replies[reply_index] if reply_index < len(self.replies) else []
                reply_index += 1
                for event in reply:
                    if isinstance(event, bytes):
                        await websocket.send(event)
                    else:
                        event = json.loads(json.dumps(event))
                        event["header"]["task_id"] = task_id
                        await websocket.send(json.dumps(event))
            elif action == "finish-task":
                await websocket.send(
                    json.dumps(
                        {
                            "header": {"task_id": task_id, "event": "task-finished"},
                            "payload": {},
                        }
                    )
                )


def _service(port: int, **kwargs) -> QwenTTSService:
    """Build a service pointed at the local fake."""
    return QwenTTSService(
        api_key="test-key",
        workspace_id="workspace",
        ws_url=f"ws://127.0.0.1:{port}",
        **kwargs,
    )


def _prepare(service: QwenTTSService, sample_rate: int = 24000) -> QwenTTSService:
    """Give a service the sample rate a pipeline would have set."""
    service._sample_rate = sample_rate
    return service


async def _run(
    provider: _FakeBailian,
    frames: list,
    *,
    sample_rate: int = 24000,
    service_kwargs: dict | None = None,
):
    """Run a service against the fake provider."""
    async with serve(provider.handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        service = _service(port, **(service_kwargs or {}))
        down, up = await run_test(
            service,
            frames_to_send=frames,
            pipeline_params=PipelineParams(audio_out_sample_rate=sample_rate),
        )
    return service, down, up, provider


def test_run_task_payload_defaults():
    """The default run-task asks for PCM, word timestamps, and the default voice."""
    service = _prepare(QwenTTSService(api_key="key", workspace_id="workspace"))
    service._task_id = "task"

    payload = service._build_run_task()

    assert payload["header"] == {
        "action": "run-task",
        "task_id": "task",
        "streaming": "duplex",
    }
    body = payload["payload"]
    assert body["task_group"] == "audio"
    assert body["task"] == "tts"
    assert body["function"] == "SpeechSynthesizer"
    assert body["model"] == "qwen-audio-3.1-tts-flash"
    assert body["input"] == {}
    parameters = body["parameters"]
    assert parameters["text_type"] == "PlainText"
    assert parameters["voice"] == "longanhuan_v3.1"
    assert parameters["format"] == "pcm"
    assert parameters["sample_rate"] == 24000
    assert parameters["word_timestamp_enabled"] is True
    assert parameters["volume"] == 50
    assert parameters["rate"] == 1.0
    assert parameters["pitch"] == 1.0
    assert "language_hints" not in parameters
    assert "instruction" not in parameters
    assert "enable_ssml" not in parameters


def test_run_task_payload_language_and_instruction():
    """A caller language string is sent as language_hints; Mandarin and English are omitted."""
    dialect = _prepare(
        QwenTTSService(
            api_key="key",
            workspace_id="workspace",
            settings=QwenTTSService.Settings(language="zh-sh", instruction="用温柔的语气"),
        )
    )
    dialect._task_id = "task"
    parameters = dialect._build_run_task()["payload"]["parameters"]
    assert parameters["language_hints"] == ["zh-sh"]
    assert parameters["instruction"] == "用温柔的语气"

    for language in (Language.ZH, Language.EN, "zh", "en", ""):
        service = _prepare(
            QwenTTSService(
                api_key="key",
                workspace_id="workspace",
                settings=QwenTTSService.Settings(language=language),
            )
        )
        service._task_id = "task"
        assert "language_hints" not in service._build_run_task()["payload"]["parameters"]


def test_language_to_service_language_returns_the_code():
    """Mandarin and English are language codes, the same as any other language."""
    service = _prepare(QwenTTSService(api_key="key", workspace_id="workspace"))

    assert service.language_to_service_language(Language.ZH) == "zh"
    assert service.language_to_service_language(Language.EN) == "en"
    assert service.language_to_service_language(Language.JA) == "ja"


def test_can_generate_metrics():
    """Usage and time-to-first-byte metrics are reported for a synthesis."""
    service = _prepare(QwenTTSService(api_key="key", workspace_id="workspace"))

    assert service.can_generate_metrics() is True


def test_build_ws_url_regions():
    """The endpoint follows the region unless a URL is given."""
    service = QwenTTSService(api_key="key", workspace_id="ws-1")
    assert service._build_ws_url() == "wss://ws-1.cn-beijing.maas.aliyuncs.com/api-ws/v1/inference"

    service = QwenTTSService(api_key="key", workspace_id="ws-1", region="eu-central-1")
    assert (
        service._build_ws_url() == "wss://ws-1.eu-central-1.maas.aliyuncs.com/api-ws/v1/inference"
    )

    service = QwenTTSService(api_key="key", workspace_id="ws-1", region="ap-southeast-1")
    assert (
        service._build_ws_url() == "wss://ws-1.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/inference"
    )

    service = QwenTTSService(
        api_key="key", workspace_id="ws-1", ws_url="ws://localhost:9999/inference"
    )
    assert service._build_ws_url() == "ws://localhost:9999/inference"


def test_finish_task_cancel_directive():
    """Cancellation is a finish-task whose input carries directive cancel."""
    service = _prepare(QwenTTSService(api_key="key", workspace_id="workspace"))
    service._task_id = "task"

    assert service._build_finish_task()["payload"] == {"input": {}}
    assert service._build_finish_task(cancel=True)["payload"] == {"input": {"directive": "cancel"}}


def test_sentence_relative_word_times_are_offset():
    """A sentence whose clock restarts is placed after the PCM already received."""
    first = offset_word_times(
        [_word("你", 0, 200), _word("好", 200, 350)],
        received_ms=0,
        seen=0,
    )
    second = offset_word_times(
        [_word("今", 0, 300)],
        received_ms=1000,
        seen=0,
    )

    assert first == [("你", 0.0, 0.2), ("好", 0.2, 0.35)]
    assert second == [("今", 1.0, 1.3)]


def test_task_relative_word_times_are_not_offset():
    """Times that already continue past the received audio stay as they are."""
    second = offset_word_times(
        [_word("今", 1000, 1400)],
        received_ms=400,
        seen=0,
    )

    assert second == [("今", 1.0, 1.4)]


def test_times_that_straddle_received_audio_are_not_shifted():
    """A begin before the received audio, with an end past it, stays put."""
    times = offset_word_times(
        [_word("今", 390, 800)],
        received_ms=400,
        seen=0,
    )

    assert times == [("今", 0.39, 0.8)]


def test_later_words_append_only_the_new_ones():
    """A later word list for the same sentence returns only words past ``seen``."""
    times = offset_word_times(
        [_word("你", 0, 200), _word("好", 200, 400), _word("呀", 400, 500)],
        received_ms=0,
        seen=2,
    )

    assert times == [("呀", 0.4, 0.5)]


@pytest.mark.asyncio
async def test_turn_sends_one_session_per_sentence_then_finishes():
    """One bot turn is one session: continue-task per sentence, then finish-task."""
    provider = _FakeBailian(
        replies=[
            [
                # 400 ms of 24 kHz 16-bit mono PCM. The word times end earlier.
                b"\x00" * int(24000 * 2 * 0.4),
                _sentence_end("", [_word("你", 0, 80), _word("好", 80, 160)], index=0),
            ],
            [b"\x00\x00" * 8, _sentence_end("", [_word("今", 0, 200)], index=1)],
        ]
    )

    _, down, _, provider = await _run(
        provider,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("你好。今天天气不错。"),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.4),
        ],
    )

    messages = provider.connections[0]["messages"]
    actions = [message["header"]["action"] for message in messages]
    assert actions[0] == "run-task"
    continues = [message for message in messages if message["header"]["action"] == "continue-task"]
    assert len(continues) == 2
    assert continues[0]["header"]["task_id"] == continues[1]["header"]["task_id"]
    assert continues[0]["payload"]["input"]["text"]
    assert actions[-1] == "finish-task"
    assert messages[-1]["payload"]["input"] == {}
    assert any(isinstance(frame, TTSAudioRawFrame) for frame in down)
    spoken = _spoken(down)
    assert "你" in spoken and "好" in spoken and "今" in spoken
    # The second sentence restarts at 0 ms. 400 ms is the first sentence's PCM.
    assert abs(_pts(down, "今") - _pts(down, "你") - seconds_to_nanoseconds(0.4)) < (
        seconds_to_nanoseconds(0.05)
    )


@pytest.mark.asyncio
async def test_sentence_begin_word_list_is_not_spoken():
    """A sentence-begin word list does not become spoken text."""
    begin = {
        "header": {"task_id": "", "event": "result-generated"},
        "payload": {
            "output": {
                "type": "sentence-begin",
                "sentence": {
                    "index": 0,
                    "words": [_word("你", 0, 200), _word("好", 200, 400)],
                },
            }
        },
    }
    provider = _FakeBailian(replies=[[b"\x00\x00" * 8, begin]])

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame("你好。", append_to_context=False), SleepFrame(sleep=0.4)],
    )

    # Spoken text is the original sentence, including its punctuation.
    frames = _text_frames(down)
    assert frames
    assert all(not frame.includes_inter_frame_spaces for frame in frames)
    assert _spoken(down) == "你好。"


@pytest.mark.asyncio
async def test_interruption_cancels_without_reconnecting():
    """An interruption cancels the session and keeps the WebSocket."""
    provider = _FakeBailian(
        replies=[[b"\x00\x00" * 8, _sentence_end("", [_word("你", 0, 200)], index=0)]]
    )

    _, _, _, provider = await _run(
        provider,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("你好。今天天气不错。"),
            SleepFrame(sleep=0.3),
            InterruptionFrame(),
            SleepFrame(sleep=0.3),
        ],
    )

    assert len(provider.connections) == 1
    finishes = [
        message
        for message in provider.connections[0]["messages"]
        if message["header"]["action"] == "finish-task"
    ]
    assert finishes
    assert finishes[0]["payload"]["input"] == {"directive": "cancel"}
    assert len(provider.connections[0]["run_tasks"]) == 1


@pytest.mark.asyncio
async def test_overlapping_speak_frame_errors():
    """A TTSSpeakFrame during an open session is rejected and does not start another."""
    provider = _FakeBailian(
        replies=[[b"\x00\x00" * 8, _sentence_end("", [_word("你", 0, 200)], index=0)]]
    )

    _, _, up, provider = await _run(
        provider,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("第一句。后面还没说完"),
            SleepFrame(sleep=0.3),
            TTSSpeakFrame("请稍等。", append_to_context=False),
            SleepFrame(sleep=0.3),
        ],
    )

    assert len(provider.connections[0]["run_tasks"]) == 1
    texts = [
        message["payload"]["input"].get("text")
        for message in provider.connections[0]["messages"]
        if message["header"]["action"] == "continue-task"
    ]
    assert all("请稍等" not in (text or "") for text in texts)
    cancels = [
        message
        for message in provider.connections[0]["messages"]
        if message["header"]["action"] == "finish-task"
        and message["payload"]["input"].get("directive") == "cancel"
    ]
    assert cancels == []
    assert any(isinstance(frame, ErrorFrame) for frame in up)


@pytest.mark.asyncio
async def test_speak_frame_between_turns_opens_its_own_session():
    """A TTSSpeakFrame after a finished turn opens its own session on the same socket."""
    provider = _FakeBailian(
        replies=[
            [b"\x00\x00" * 8, _sentence_end("", [_word("你", 0, 200)], index=0)],
            [b"\x00\x00" * 8, _sentence_end("", [_word("请", 0, 200)], index=0)],
        ]
    )

    _, _, up, provider = await _run(
        provider,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("你好。"),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.4),
            TTSSpeakFrame("请稍等。", append_to_context=False),
            SleepFrame(sleep=0.4),
        ],
    )

    assert len(provider.connections) == 1
    messages = provider.connections[0]["messages"]
    actions = [message["header"]["action"] for message in messages]
    first_finish = actions.index("finish-task")
    assert actions[: first_finish + 1] == ["run-task", "continue-task", "finish-task"]
    first_task_id = messages[0]["header"]["task_id"]
    assert messages[1]["header"]["task_id"] == first_task_id
    assert messages[first_finish]["header"]["task_id"] == first_task_id
    assert messages[first_finish]["payload"]["input"] == {}
    assert "你好" in messages[1]["payload"]["input"]["text"]

    second_run = actions.index("run-task", first_finish)
    second_task_id = messages[second_run]["header"]["task_id"]
    assert second_task_id != first_task_id
    speak = next(
        message
        for message in messages[second_run:]
        if message["header"]["action"] == "continue-task"
    )
    assert speak["header"]["task_id"] == second_task_id
    assert "请稍等" in speak["payload"]["input"]["text"]
    overlap = [
        frame for frame in up if isinstance(frame, ErrorFrame) and "already open" in frame.error
    ]
    assert overlap == []


@pytest.mark.asyncio
async def test_voice_change_finishes_session_and_starts_another():
    """Changing voice finishes the open session, then the next sentence uses a new task."""
    provider = _FakeBailian(
        replies=[
            [b"\x00\x00" * 8, _sentence_end("", [_word("你", 0, 200)], index=0)],
            [b"\x00\x00" * 8, _sentence_end("", [_word("今", 0, 200)], index=0)],
        ]
    )

    _, _, _, provider = await _run(
        provider,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("你好。下"),
            SleepFrame(sleep=0.3),
            TTSUpdateSettingsFrame(delta=QwenTTSService.Settings(voice="other-voice")),
            LLMTextFrame("一句。"),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.4),
        ],
    )

    assert len(provider.connections) == 1
    run_tasks = provider.connections[0]["run_tasks"]
    assert len(run_tasks) == 2
    assert run_tasks[0]["header"]["task_id"] != run_tasks[1]["header"]["task_id"]
    assert run_tasks[0]["payload"]["parameters"]["voice"] == "longanhuan_v3.1"
    assert run_tasks[1]["payload"]["parameters"]["voice"] == "other-voice"
    messages = provider.connections[0]["messages"]
    finish_at = next(
        index
        for index, message in enumerate(messages)
        if message["header"]["action"] == "finish-task"
    )
    second_run = next(
        index
        for index, message in enumerate(messages)
        if message["header"]["action"] == "run-task" and index > 0
    )
    assert finish_at < second_run
    assert messages[finish_at]["payload"]["input"] == {}


@pytest.mark.asyncio
async def test_unsupported_sample_rate_errors_without_connecting():
    """A pipeline sample rate outside the provider's set is rejected before connect."""
    provider = _FakeBailian()

    _, _, up, provider = await _run(
        provider,
        [TTSSpeakFrame("你好。"), SleepFrame(sleep=0.2)],
        sample_rate=11025,
    )

    assert provider.connections == []
    assert any(isinstance(frame, ErrorFrame) for frame in up)


@pytest.mark.asyncio
async def test_continued_word_times_are_not_shifted():
    """Times that already continue past the audio already timed stay put."""
    provider = _FakeBailian(
        replies=[
            [b"\x00\x00" * 8, _sentence_end("", [_word("你", 0, 1000)], index=0)],
            [b"\x00\x00" * 8, _sentence_end("", [_word("今", 1000, 1400)], index=1)],
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("你好。今天天气不错。"),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.4),
        ],
    )

    assert any(isinstance(frame, TTSAudioRawFrame) for frame in down)
    # 今 begins at 1000 ms and already continues past the PCM received so far.
    assert abs(_pts(down, "今") - _pts(down, "你") - seconds_to_nanoseconds(1.0)) < (
        seconds_to_nanoseconds(0.05)
    )


@pytest.mark.asyncio
async def test_session_clock_that_straddles_received_audio_is_not_shifted():
    """A begin before the received PCM and an end past it stays on the session clock."""
    provider = _FakeBailian(
        replies=[
            [
                b"\x00" * int(24000 * 2 * 0.4),
                _sentence_end("", [_word("你", 0, 1000)], index=0),
            ],
            [b"\x00\x00" * 8, _sentence_end("", [_word("今", 380, 800)], index=1)],
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("你好。今天天气不错。"),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.4),
        ],
    )

    # 今 stays at 380 ms on the session clock.
    assert abs(_pts(down, "今") - _pts(down, "你") - seconds_to_nanoseconds(0.38)) < (
        seconds_to_nanoseconds(0.05)
    )


@pytest.mark.asyncio
async def test_chinese_character_timestamps_keep_characters_together():
    """One-character Chinese timestamps must not gain spaces between characters.

    Language is left empty, which is how Mandarin is requested. The characters
    still come back one at a time, so they take the spacing path Cartesia uses
    for Chinese.
    """
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end("", [_word("你", 0, 200), _word("好", 200, 400)], index=0),
            ]
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame("你好。", append_to_context=False), SleepFrame(sleep=0.4)],
    )

    frames = _text_frames(down)
    assert frames
    assert all(frame.includes_inter_frame_spaces for frame in frames)
    spoken = _spoken(down)
    assert " " not in spoken
    assert "你好" in spoken


@pytest.mark.asyncio
async def test_glued_punctuation_character_timestamps_keep_chinese_together():
    """Provider tokens that glue punctuation to a character still spell the original sentence."""
    words = [
        _word("好", 0, 80),
        _word("、的", 80, 160),
        _word("，那", 160, 240),
        _word("我", 240, 320),
        _word("就", 320, 400),
        _word("先", 400, 480),
        _word("退", 480, 560),
        _word("下", 560, 640),
        _word("了", 640, 720),
        _word("。", 720, 800),
    ]
    provider = _FakeBailian(replies=[[b"\x00\x00" * 8, _sentence_end("", words, index=0)]])

    _, down, _, _ = await _run(
        provider,
        [
            TTSSpeakFrame("好的，那我就先退下了。", append_to_context=False),
            SleepFrame(sleep=0.4),
        ],
    )

    frames = _text_frames(down)
    assert frames
    assert all(frame.includes_inter_frame_spaces for frame in frames)
    spoken = _spoken(down)
    assert " " not in spoken
    assert spoken == "好的，那我就先退下了。"


@pytest.mark.asyncio
async def test_documented_punctuation_character_timestamps_keep_chinese_together():
    """Document-style tokens with a separate comma and a trailing stop stay unspaced."""
    words = [
        _word("你", 0, 80),
        _word("好", 80, 160),
        _word("，", 160, 200),
        _word("成。", 200, 320),
    ]
    provider = _FakeBailian(replies=[[b"\x00\x00" * 8, _sentence_end("", words, index=0)]])

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame("你好，成。", append_to_context=False), SleepFrame(sleep=0.4)],
    )

    frames = _text_frames(down)
    assert frames
    assert all(frame.includes_inter_frame_spaces for frame in frames)
    spoken = _spoken(down)
    assert " " not in spoken
    assert spoken == "你好，成。"


@pytest.mark.asyncio
async def test_original_enumeration_comma_is_kept_in_spoken_text():
    """An enumeration comma that belongs to the spoken sentence stays in the assembled text."""
    words = [
        _word("我", 0, 60),
        _word("想", 60, 120),
        _word("吃", 120, 180),
        _word("苹", 180, 240),
        _word("果", 240, 300),
        _word("、香", 300, 380),
        _word("蕉", 380, 460),
        _word("。", 460, 520),
    ]
    provider = _FakeBailian(replies=[[b"\x00\x00" * 8, _sentence_end("", words, index=0)]])

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame("我想吃苹果、香蕉。", append_to_context=False), SleepFrame(sleep=0.4)],
    )

    frames = _text_frames(down)
    assert frames
    assert all(frame.includes_inter_frame_spaces for frame in frames)
    spoken = _spoken(down)
    assert " " not in spoken
    assert spoken == "我想吃苹果、香蕉。"


@pytest.mark.asyncio
async def test_later_indexed_word_batch_keeps_skipped_original_characters():
    """A later indexed word list still keeps original characters skipped between spans."""
    original = "你好。"
    first = [_word("你", 0, 80, begin_index=0, end_index=1)]
    second = [
        _word("你", 0, 80, begin_index=0, end_index=1),
        _word("。", 160, 200, begin_index=2, end_index=3),
    ]
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end("", first, index=0, original_text=original),
                _sentence_end("", second, index=0, original_text=original),
            ]
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame(original, append_to_context=False), SleepFrame(sleep=0.4)],
    )

    frames = _text_frames(down)
    assert frames
    spoken = _spoken(down)
    assert " " not in spoken
    assert spoken == original
    assert [frame.text for frame in frames] == ["你", "好。"]


@pytest.mark.asyncio
async def test_later_indexed_word_batch_does_not_repeat_original_text():
    """A later indexed word list for the same sentence does not repeat unspoken original text."""
    original = "好的，那我就先退下了。"
    first = [
        _word("好", 0, 80, begin_index=0, end_index=1),
        _word("的", 80, 160, begin_index=1, end_index=2),
    ]
    second = [
        _word("好", 0, 80, begin_index=0, end_index=1),
        _word("的", 80, 160, begin_index=1, end_index=2),
        _word("那", 160, 240, begin_index=3, end_index=4),
        _word("我", 240, 320, begin_index=4, end_index=5),
        _word("就", 320, 400, begin_index=5, end_index=6),
        _word("先", 400, 480, begin_index=6, end_index=7),
        _word("退", 480, 560, begin_index=7, end_index=8),
        _word("下", 560, 640, begin_index=8, end_index=9),
        _word("了", 640, 720, begin_index=9, end_index=10),
        _word("。", 720, 800, begin_index=10, end_index=11),
    ]
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end("", first, index=0, original_text=original),
                _sentence_end("", second, index=0, original_text=original),
            ]
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame(original, append_to_context=False), SleepFrame(sleep=0.4)],
    )

    frames = _text_frames(down)
    assert frames
    spoken = _spoken(down)
    assert " " not in spoken
    assert spoken == original


@pytest.mark.asyncio
async def test_later_word_batch_keeps_comma_from_original_sentence():
    """A later word list for the same sentence still keeps punctuation from the original."""
    first = [_word("好", 0, 80), _word("、的", 80, 160)]
    second = [
        _word("好", 0, 80),
        _word("、的", 80, 160),
        _word("，那", 160, 240),
        _word("我", 240, 320),
        _word("就", 320, 400),
        _word("先", 400, 480),
        _word("退", 480, 560),
        _word("下", 560, 640),
        _word("了", 640, 720),
        _word("。", 720, 800),
    ]
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end("", first, index=0),
                _sentence_end("", second, index=0),
            ]
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [
            TTSSpeakFrame("好的，那我就先退下了。", append_to_context=False),
            SleepFrame(sleep=0.4),
        ],
    )

    frames = _text_frames(down)
    assert frames
    assert all(frame.includes_inter_frame_spaces for frame in frames)
    spoken = _spoken(down)
    assert " " not in spoken
    assert spoken == "好的，那我就先退下了。"


@pytest.mark.asyncio
async def test_unmatched_sentence_index_strips_leading_timestamp_marks():
    """Without the spoken sentence, leading marks are dropped and not restored."""
    words = [
        _word("好", 0, 80),
        _word("、的", 80, 160),
        _word("，那", 160, 240),
        _word("我", 240, 320),
        _word("就", 320, 400),
        _word("先", 400, 480),
        _word("退", 480, 560),
        _word("下", 560, 640),
        _word("了", 640, 720),
        _word("。", 720, 800),
    ]
    provider = _FakeBailian(replies=[[b"\x00\x00" * 8, _sentence_end("", words, index=1)]])

    _, down, _, _ = await _run(
        provider,
        [
            TTSSpeakFrame("好的，那我就先退下了。", append_to_context=False),
            SleepFrame(sleep=0.4),
        ],
    )

    frames = _text_frames(down)
    assert frames
    spoken = _spoken(down)
    assert " " not in spoken
    assert "、" not in spoken
    assert spoken == "好的那我就先退下了。"


@pytest.mark.asyncio
async def test_leading_sentence_punctuation_is_kept():
    """Punctuation at the start of the spoken sentence stays in the assembled text."""
    words = [_word("你", 0, 80), _word("好", 80, 160), _word("。", 160, 200)]
    provider = _FakeBailian(replies=[[b"\x00\x00" * 8, _sentence_end("", words, index=0)]])

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame("，你好。", append_to_context=False), SleepFrame(sleep=0.4)],
    )

    frames = _text_frames(down)
    assert frames
    spoken = _spoken(down)
    assert " " not in spoken
    assert spoken == "，你好。"


@pytest.mark.asyncio
async def test_timestamp_indices_restore_original_characters():
    """A wrong provider character still follows the original sentence span."""
    original = "虾饺，人均。"
    words = [
        _word("虾", 0, 80, begin_index=0, end_index=1),
        _word("绞饺，", 80, 200, begin_index=1, end_index=3),
        _word("人", 200, 280, begin_index=3, end_index=4),
        _word("均", 280, 360, begin_index=4, end_index=5),
        _word("。", 360, 400, begin_index=5, end_index=6),
    ]
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end("", words, index=0, original_text=original),
            ]
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame(original, append_to_context=False), SleepFrame(sleep=0.4)],
    )

    frames = _text_frames(down)
    assert frames
    spoken = _spoken(down)
    assert "绞" not in spoken
    assert " " not in spoken
    assert spoken == original
    assert all(frame.includes_inter_frame_spaces for frame in frames)
    assert all("绞" not in frame.text for frame in frames)


@pytest.mark.asyncio
async def test_english_word_timestamps_keep_spaces_between_words():
    """Spaced English words must not take the per-character timestamp path."""
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end(
                    "",
                    [
                        _word("Hello", 0, 200, begin_index=0, end_index=5),
                        _word("world", 200, 500, begin_index=6, end_index=11),
                    ],
                    index=0,
                    original_text="Hello world.",
                ),
            ]
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame("Hello world.", append_to_context=False), SleepFrame(sleep=0.4)],
    )

    frames = _text_frames(down)
    assert frames
    assert all(not frame.includes_inter_frame_spaces for frame in frames)
    assert "Hello world" in _spoken(down)


@pytest.mark.asyncio
async def test_two_character_chinese_token_keeps_history_unspaced():
    """A two-character Chinese timestamp still keeps the assembled sentence unspaced."""
    original = "你好世界。"
    words = [
        _word("你好", 0, 200, begin_index=0, end_index=2),
        _word("世界", 200, 400, begin_index=2, end_index=4),
        _word("。", 400, 480, begin_index=4, end_index=5),
    ]
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end("", words, index=0, original_text=original),
            ]
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame(original, append_to_context=False), SleepFrame(sleep=0.4)],
        service_kwargs={"settings": QwenTTSService.Settings(language="zh")},
    )

    frames = _text_frames(down)
    assert frames
    spoken = _spoken(down)
    assert " " not in spoken
    assert spoken == original
    assert all(frame.includes_inter_frame_spaces for frame in frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["zh", "ja", "th"])
async def test_whole_words_keep_unspaced_history(language: str):
    """Whole-word timestamps keep an unspaced sentence unspaced."""
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end("", [_word("你好", 0, 200), _word("世界", 200, 500)], index=0),
            ]
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame("你好世界。", append_to_context=False), SleepFrame(sleep=0.4)],
        service_kwargs={"settings": QwenTTSService.Settings(language=language)},
    )

    frames = _text_frames(down)
    assert frames
    spoken = _spoken(down)
    assert " " not in spoken
    assert "你好世界" in spoken
    assert all(frame.includes_inter_frame_spaces for frame in frames)


@pytest.mark.asyncio
async def test_glued_period_indices_keep_original_sentence():
    """A character timestamp that carries a trailing stop still spells the original sentence."""
    original = "合成。"
    words = [
        _word("合", 0, 80, begin_index=0, end_index=1),
        _word("成。", 80, 160, begin_index=1, end_index=2),
    ]
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end("", words, index=0, original_text=original),
            ]
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame(original, append_to_context=False), SleepFrame(sleep=0.4)],
    )

    frames = _text_frames(down)
    assert frames
    spoken = _spoken(down)
    assert " " not in spoken
    assert spoken == original


@pytest.mark.asyncio
async def test_leading_space_in_original_text_keeps_index_alignment():
    """Timestamp indices still name the original sentence when it starts with a space."""
    original = " 虾饺。"
    words = [
        _word("虾", 0, 80, begin_index=1, end_index=2),
        _word("绞饺", 80, 200, begin_index=2, end_index=3),
        _word("。", 200, 280, begin_index=3, end_index=4),
    ]
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end("", words, index=0, original_text=original),
            ]
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame("虾饺。", append_to_context=False), SleepFrame(sleep=0.4)],
    )

    frames = _text_frames(down)
    assert frames
    spoken = _spoken(down)
    assert "绞" not in spoken
    assert " " not in spoken
    assert spoken == "虾饺。"


@pytest.mark.asyncio
async def test_timestamp_index_gap_keeps_skipped_original_characters():
    """A gap between timestamp spans still keeps the skipped original characters."""
    original = "你好。"
    words = [
        _word("你", 0, 80, begin_index=0, end_index=1),
        _word("。", 160, 200, begin_index=2, end_index=3),
    ]
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end("", words, index=0, original_text=original),
            ]
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame(original, append_to_context=False), SleepFrame(sleep=0.4)],
    )

    frames = _text_frames(down)
    assert frames
    spoken = _spoken(down)
    assert " " not in spoken
    assert spoken == original


@pytest.mark.asyncio
async def test_trailing_index_gap_keeps_skipped_original_characters():
    """Characters after the last timestamp span still stay in the restored sentence."""
    original = "你好世界"
    words = [
        _word("你", 0, 80, begin_index=0, end_index=1),
        _word("好", 80, 160, begin_index=1, end_index=2),
    ]
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end("", words, index=0, original_text=original),
            ]
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame(original, append_to_context=False), SleepFrame(sleep=0.4)],
    )

    frames = _text_frames(down)
    assert frames
    spoken = _spoken(down)
    assert " " not in spoken
    assert spoken == original


@pytest.mark.asyncio
async def test_invalid_timestamp_indices_fall_back_to_text_alignment():
    """Unusable indices still assemble the spoken sentence from provider text."""
    words = [
        _word("你", 0, 80),
        _word("好", 80, 160),
        _word("。", 160, 200),
    ]
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end("", words, index=0),
            ]
        ]
    )

    _, down, _, _ = await _run(
        provider,
        [TTSSpeakFrame("你好。", append_to_context=False), SleepFrame(sleep=0.4)],
    )

    frames = _text_frames(down)
    assert frames
    spoken = _spoken(down)
    assert " " not in spoken
    assert spoken == "你好。"


@pytest.mark.asyncio
async def test_later_sentence_cumulative_indices_restore_original_characters():
    """A later sentence with turn-cumulative indices still follows the original characters."""
    first = "肉夹馍。"
    second = "我要肉夹馍。"
    first_words = [
        _word("肉", 0, 80, begin_index=0, end_index=1),
        _word("夹", 80, 160, begin_index=1, end_index=2),
        _word("膜", 160, 240, begin_index=2, end_index=3),
        _word("。", 240, 320, begin_index=3, end_index=4),
    ]
    second_words = [
        _word("我", 0, 80, begin_index=4, end_index=5),
        _word("要", 80, 160, begin_index=5, end_index=6),
        _word("肉", 160, 240, begin_index=6, end_index=7),
        _word("夹", 240, 320, begin_index=7, end_index=8),
        _word("膜", 320, 400, begin_index=8, end_index=9),
        _word("。", 400, 480, begin_index=9, end_index=10),
    ]
    provider = _FakeBailian(
        replies=[
            [
                b"\x00\x00" * 8,
                _sentence_end("", first_words, index=0, original_text=first),
            ],
            [
                b"\x00\x00" * 8,
                _sentence_end("", second_words, index=1, original_text=second),
            ],
        ]
    )
    warnings: list[str] = []
    handler_id = logger.add(
        lambda message: warnings.append(str(message)), level="WARNING", format="{message}"
    )

    try:
        _, down, _, _ = await _run(
            provider,
            [
                LLMFullResponseStartFrame(),
                LLMTextFrame(first + second),
                LLMFullResponseEndFrame(),
                SleepFrame(sleep=0.6),
            ],
        )
    finally:
        logger.remove(handler_id)

    spoken = _spoken(down)
    assert "膜" not in spoken
    assert spoken == first + second
    assert not [message for message in warnings if "Dropping word" in message]


@pytest.mark.asyncio
async def test_task_failed_leaves_the_socket_up():
    """A task-failed event is reported and does not close the WebSocket."""
    provider = _FakeBailian(fail_code="SERVER_BUSY")

    service, _, up, provider = await _run(
        provider,
        [TTSSpeakFrame("你好。"), SleepFrame(sleep=0.6)],
    )

    assert provider.connections[0]["closed_after_failure"] is False
    assert len(provider.connections) == 1
    errors = [frame for frame in up if isinstance(frame, ErrorFrame)]
    assert any("SERVER_BUSY" in frame.error for frame in errors)
    assert service.is_usable


@pytest.mark.asyncio
async def test_error_code_prefix_requires_the_underscore():
    """AUTH_ is authentication; a code that only starts with AUTH is not."""
    provider = _FakeBailian(fail_code="AUTHENTICATION")

    service, _, up, _ = await _run(
        provider,
        [TTSSpeakFrame("你好。"), SleepFrame(sleep=0.6)],
    )

    errors = [
        frame for frame in up if isinstance(frame, ErrorFrame) and "AUTHENTICATION" in frame.error
    ]
    assert errors
    assert errors[0].category != ErrorCategory.AUTHENTICATION
    assert service.is_usable


@pytest.mark.asyncio
async def test_auth_underscore_code_is_authentication():
    """An AUTH_ code is an authentication error and still leaves the socket up."""
    provider = _FakeBailian(fail_code="AUTH_INVALID")

    service, _, up, provider = await _run(
        provider,
        [TTSSpeakFrame("你好。"), SleepFrame(sleep=0.6)],
    )

    errors = [
        frame for frame in up if isinstance(frame, ErrorFrame) and "AUTH_INVALID" in frame.error
    ]
    assert errors
    assert errors[0].category == ErrorCategory.AUTHENTICATION
    assert not service.is_usable
    assert provider.connections[0]["closed_after_failure"] is False


@pytest.mark.asyncio
async def test_run_tts_does_not_connect():
    """Text is sent on the socket start() opened. run_tts does not connect."""
    service = _prepare(QwenTTSService(api_key="key", workspace_id="workspace"))
    called = False

    async def _connect():
        nonlocal called
        called = True

    service._connect = _connect

    frames = [frame async for frame in service.run_tts("你好。", "ctx-1")]

    assert frames == [None] or any(isinstance(frame, ErrorFrame) for frame in frames)
    assert not called
