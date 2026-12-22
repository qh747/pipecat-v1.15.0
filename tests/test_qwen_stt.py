#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Qwen real-time speech-to-text service."""

import asyncio
import json
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

import pytest
from websockets.asyncio.server import serve
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
)
from pipecat.services.qwen.stt import QwenSTTService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language


def _result(
    text: str,
    *,
    sentence_id: int = 1,
    end: bool = False,
    heartbeat: bool = False,
    stash: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a ``result-generated`` event."""
    sentence: dict[str, Any] = {
        "sentence_id": sentence_id,
        "text": text,
        "sentence_end": end,
        "heartbeat": heartbeat,
        "begin_time": 0,
        "end_time": 100,
        "words": [],
    }
    if stash is not None:
        sentence["stash"] = stash
    return {
        "header": {"event": "result-generated"},
        "payload": {"output": {"sentence": sentence}},
    }


@dataclass
class _FakeBailian:
    """Local fake of the Bailian real-time ASR WebSocket API."""

    results: list[dict[str, Any]] = field(default_factory=list)
    start_delay: float = 0.0
    send_started: bool = True
    fail_code: str | None = None
    reject_status: HTTPStatus | None = None
    drop_after_audio: int | None = None
    connections: list[dict[str, Any]] = field(default_factory=list)
    handshakes: int = 0

    # Only the first connection fails or drops, so a test can observe the
    # reconnect landing on a healthy session.
    fail_once: bool = True
    drop_once: bool = True
    failed: bool = field(default=False, init=False)
    dropped: bool = field(default=False, init=False)

    async def process_request(self, connection, request):
        """Reject the handshake when the test asks for it."""
        self.handshakes += 1
        if self.reject_status is not None:
            return connection.respond(self.reject_status, "rejected\n")
        return None

    async def handle(self, websocket):
        """Answer ``run-task`` and script the configured events."""
        connection: dict[str, Any] = {
            "run_task": None,
            "messages": [],
            "audio": 0,
            "order": [],
        }
        self.connections.append(connection)

        async for message in websocket:
            if isinstance(message, bytes):
                connection["audio"] += 1
                connection["order"].append("audio")
                if (
                    self.drop_after_audio is not None
                    and connection["audio"] == self.drop_after_audio
                    and not (self.drop_once and self.dropped)
                ):
                    self.dropped = True
                    websocket.transport.abort()
                    return
                continue

            data = json.loads(message)
            action = data["header"]["action"]
            connection["messages"].append(data)
            connection["order"].append(action)

            if action == "run-task":
                connection["run_task"] = data
                if self.start_delay:
                    await asyncio.sleep(self.start_delay)
                if self.send_started:
                    connection["order"].append("task-started")
                    await websocket.send(
                        json.dumps(
                            {
                                "header": {
                                    "task_id": data["header"]["task_id"],
                                    "event": "task-started",
                                },
                                "payload": {},
                            }
                        )
                    )
                for event in self.results:
                    await websocket.send(json.dumps(event))
                if self.fail_code and not (self.fail_once and self.failed):
                    self.failed = True
                    await websocket.send(
                        json.dumps(
                            {
                                "header": {
                                    "task_id": data["header"]["task_id"],
                                    "event": "task-failed",
                                    "error_code": self.fail_code,
                                    "error_message": self.fail_code,
                                },
                                "payload": {},
                            }
                        )
                    )
                    await websocket.close()
                    return
            elif action == "finish-task":
                await websocket.send(
                    json.dumps(
                        {
                            "header": {
                                "task_id": data["header"]["task_id"],
                                "event": "task-finished",
                            },
                            "payload": {},
                        }
                    )
                )


def _service(port: int, **kwargs) -> QwenSTTService:
    """Build a service pointed at the local fake."""
    return QwenSTTService(
        api_key="test-key",
        workspace_id="workspace",
        ws_url=f"ws://127.0.0.1:{port}",
        **kwargs,
    )


def _audio_frames(count: int) -> list:
    """Build 20 ms audio frames."""
    frames = []
    for _ in range(count):
        frames.append(
            InputAudioRawFrame(audio=b"\x00\x00" * 320, sample_rate=16000, num_channels=1)
        )
        frames.append(SleepFrame(sleep=0.02))
    return frames


async def _run(provider: _FakeBailian, *, frames: list | None = None):
    """Run a service against the fake provider."""
    async with serve(
        provider.handle, "127.0.0.1", 0, process_request=provider.process_request
    ) as server:
        port = server.sockets[0].getsockname()[1]
        service = _service(port)
        frames = frames if frames is not None else _audio_frames(5) + [SleepFrame(sleep=0.1)]
        down, up = await run_test(service, frames_to_send=frames)
    return service, down, up


def test_run_task_payload_defaults():
    """The default run-task carries the required parameters."""
    service = QwenSTTService(api_key="key", workspace_id="workspace")
    service._sample_rate = 16000
    service._task_id = "task"

    payload = service._build_run_task()
    assert payload["header"] == {
        "action": "run-task",
        "task_id": "task",
        "streaming": "duplex",
    }
    assert payload["payload"]["model"] == "qwen-audio-3.1-asr-flash-streaming"
    assert payload["payload"]["input"] == {}
    parameters = payload["payload"]["parameters"]
    assert parameters["format"] == "pcm"
    assert parameters["sample_rate"] == 16000
    assert parameters["heartbeat"] is True
    assert parameters["keep_dialect"] is False
    assert parameters["vad_model"] == "far_field_meeting_16k"
    assert parameters["max_sentence_silence"] == 800
    assert "language_hints" not in parameters
    assert "vocabulary" not in parameters


def test_run_task_payload_settings():
    """Configured settings are sent, and unset ones are omitted."""
    service = QwenSTTService(
        api_key="key",
        workspace_id="workspace",
        settings=QwenSTTService.Settings(
            language=Language.ZH,
            keep_dialect=True,
            vad_model="near_meeting_16k",
            max_sentence_silence=1200,
            multi_threshold_mode_enabled=True,
            speech_noise_threshold=-0.2,
            vocabulary={"璇枢系统": 5, "洛柯": 50},
            vocabulary_id="list-1",
            special_word_filter={"filter_with_empty": {"word_list": ["报告"]}},
            heartbeat=False,
        ),
    )
    service._sample_rate = 8000
    service._task_id = "task"

    parameters = service._build_run_task()["payload"]["parameters"]

    assert parameters["sample_rate"] == 8000
    assert parameters["language_hints"] == ["zh"]
    assert parameters["keep_dialect"] is True
    assert parameters["vad_model"] == "near_meeting_16k"
    assert parameters["max_sentence_silence"] == 1200
    assert parameters["multi_threshold_mode_enabled"] is True
    assert parameters["speech_noise_threshold"] == -0.2
    assert parameters["vocabulary"] == {"璇枢系统": 5, "洛柯": 50}
    assert parameters["vocabulary_id"] == "list-1"
    assert parameters["heartbeat"] is False
    assert json.loads(parameters["special_word_filter"]) == {
        "filter_with_empty": {"word_list": ["报告"]}
    }


def test_build_ws_url_regions():
    """The endpoint follows the region unless a URL is given."""
    service = QwenSTTService(api_key="key", workspace_id="ws-1")
    assert service._build_ws_url() == "wss://ws-1.cn-beijing.maas.aliyuncs.com/api-ws/v1/inference"

    service = QwenSTTService(api_key="key", workspace_id="ws-1", region="eu-central-1")
    assert (
        service._build_ws_url() == "wss://ws-1.eu-central-1.maas.aliyuncs.com/api-ws/v1/inference"
    )

    service = QwenSTTService(api_key="key", workspace_id="ws-1", region="ap-southeast-1")
    assert (
        service._build_ws_url() == "wss://ws-1.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/inference"
    )

    service = QwenSTTService(
        api_key="key", workspace_id="ws-1", ws_url="ws://localhost:9999/inference"
    )
    assert service._build_ws_url() == "ws://localhost:9999/inference"


def test_language_mapping():
    """Only languages the model accepts are sent as hints."""
    service = QwenSTTService(
        api_key="key",
        workspace_id="workspace",
        settings=QwenSTTService.Settings(language=Language.ZH),
    )
    assert service._settings.language == "zh"
    assert not isinstance(service._settings.language, Language)
    service._sample_rate = 16000
    service._task_id = "task"
    assert service._build_run_task()["payload"]["parameters"]["language_hints"] == ["zh"]

    unsupported = QwenSTTService(
        api_key="key",
        workspace_id="workspace",
        settings=QwenSTTService.Settings(language=Language.KM),
    )
    assert unsupported.language_to_service_language(Language.KM) is None
    unsupported._sample_rate = 16000
    unsupported._task_id = "task"
    assert "language_hints" not in unsupported._build_run_task()["payload"]["parameters"]


@pytest.mark.asyncio
async def test_waits_for_task_started_before_sending_audio():
    """Audio buffered during the handshake is flushed after task-started."""
    provider = _FakeBailian(start_delay=0.2)

    _, _, _ = await _run(provider, frames=_audio_frames(10) + [SleepFrame(sleep=0.2)])

    first = provider.connections[0]
    assert first["order"].index("task-started") < first["order"].index("audio")
    assert first["audio"] >= 1


@pytest.mark.asyncio
async def test_result_mapping():
    """Heartbeats and empty text are skipped; sentences are finalized."""
    provider = _FakeBailian(
        results=[
            _result("", sentence_id=1),
            _result("ignored", sentence_id=0, heartbeat=True),
            _result("你", sentence_id=1),
            _result("你好", sentence_id=1, end=True),
            _result("", sentence_id=2, stash={"text": "下一句"}),
        ]
    )

    _, down, _ = await _run(provider)

    interims = [f for f in down if isinstance(f, InterimTranscriptionFrame)]
    finals = [f for f in down if isinstance(f, TranscriptionFrame)]

    assert [f.text for f in interims] == ["你"]
    assert [f.text for f in finals] == ["你好"]
    assert finals[0].finalized is True


@pytest.mark.asyncio
async def test_interim_deduplication():
    """The same interim text for a sentence is pushed once."""
    provider = _FakeBailian(
        results=[
            _result("你", sentence_id=1),
            _result("你", sentence_id=1),
            _result("你好", sentence_id=1),
            _result("你好", sentence_id=1, end=True),
        ]
    )

    _, down, _ = await _run(provider)

    texts = [f.text for f in down if isinstance(f, InterimTranscriptionFrame)]
    assert texts == ["你", "你好"]


@pytest.mark.asyncio
async def test_reconnect_resends_run_task_with_a_new_task_id():
    """A dropped connection starts a new session."""
    provider = _FakeBailian(drop_after_audio=2)

    service, _, _ = await _run(provider, frames=_audio_frames(20))

    assert len(provider.connections) >= 2
    first, second = provider.connections[0]["run_task"], provider.connections[1]["run_task"]
    assert first["header"]["task_id"] != second["header"]["task_id"]
    assert service.is_usable
    # The reconnect drops audio instead of replaying it.
    assert service._buffer_audio is False
    assert service._pending_audio == b""


@pytest.mark.asyncio
async def test_error_reconnect_drops_audio():
    """Audio is dropped, not buffered, while an errored session reconnects."""
    service = QwenSTTService(api_key="key", workspace_id="workspace")
    service._sample_rate = 16000
    service._session_started.clear()
    service._buffer_audio = False

    sent = [frame async for frame in service.run_stt(b"\x00\x00" * 320)]

    assert sent == [None]
    assert service._pending_audio == b""


def test_buffered_audio_is_capped():
    """Only the last second of buffered audio is kept."""
    service = QwenSTTService(api_key="key", workspace_id="workspace")
    service._sample_rate = 16000

    service._buffer(b"a" * 40000)

    assert len(service._pending_audio) == 32000


@pytest.mark.asyncio
async def test_buffered_audio_survives_a_failed_connect_attempt():
    """Audio captured before a failed attempt is kept for the retry."""
    service = QwenSTTService(api_key="key", workspace_id="workspace")
    service._pending_audio.extend(b"abc")

    await service._disconnect_websocket()

    assert service._pending_audio == b"abc"


@pytest.mark.asyncio
async def test_on_disconnected_fires():
    """The base-class disconnect event runs when a connection ends."""
    service = QwenSTTService(api_key="key", workspace_id="workspace")
    seen: list[QwenSTTService] = []

    @service.event_handler("on_disconnected")
    async def on_disconnected(stt):
        seen.append(stt)

    await service._disconnect_websocket()
    await asyncio.sleep(0.01)

    assert seen == [service]


@pytest.mark.asyncio
async def test_missing_task_started_reconnects(monkeypatch):
    """A session that never starts is retried."""
    from pipecat.services.qwen import stt as qwen_stt

    monkeypatch.setattr(qwen_stt, "_SESSION_START_TIMEOUT", 0.05)
    provider = _FakeBailian(send_started=False)

    await _run(provider, frames=_audio_frames(10) + [SleepFrame(sleep=0.1)])

    assert len(provider.connections) >= 2


@pytest.mark.asyncio
async def test_task_failed_permanent():
    """A configuration error makes the service unusable."""
    provider = _FakeBailian(fail_code="UNSUPPORTED_FORMAT")

    service, _, up = await _run(provider, frames=_audio_frames(2) + [SleepFrame(sleep=0.2)])

    assert not service.is_usable
    assert any(isinstance(f, ErrorFrame) for f in up)


@pytest.mark.asyncio
async def test_task_failed_transient_reconnects():
    """A server-side failure is retried."""
    provider = _FakeBailian(fail_code="SERVER_BUSY")

    service, _, _ = await _run(provider, frames=_audio_frames(5) + [SleepFrame(sleep=0.2)])

    assert service.is_usable
    assert len(provider.connections) >= 2


@pytest.mark.asyncio
async def test_finish_task_on_end():
    """A graceful stop finishes the ASR session."""
    provider = _FakeBailian()

    await _run(provider)

    actions = [message["header"]["action"] for message in provider.connections[0]["messages"]]
    assert "finish-task" in actions


@pytest.mark.asyncio
async def test_update_context_while_running():
    """Context updates use continue-task on a running session."""
    service = QwenSTTService(api_key="key", workspace_id="workspace")
    sent: list[str] = []

    class _FakeWebSocket:
        state = State.OPEN

        async def send(self, message):
            sent.append(message)

    service._websocket = _FakeWebSocket()
    service._task_id = "task"
    service._session_started.set()

    context = [{"role": "user", "content": [{"type": "input_text", "text": "璇枢系统"}]}]
    await service.update_context(context)

    data = json.loads(sent[0])
    assert data["header"]["action"] == "continue-task"
    assert data["payload"]["input"]["context"] == context


@pytest.mark.asyncio
async def test_update_context_while_disconnected_is_stored():
    """Context set before a session starts is used by the next run-task."""
    service = QwenSTTService(api_key="key", workspace_id="workspace")
    service._task_id = "task"

    context = [{"role": "user", "content": [{"type": "input_text", "text": "璇枢系统"}]}]
    await service.update_context(context)
    service._sample_rate = 16000

    assert service._build_run_task()["payload"]["input"] == {"context": context}


@pytest.mark.asyncio
async def test_handshake_401_is_permanent():
    """A rejected handshake leaves the service unusable."""
    provider = _FakeBailian(reject_status=HTTPStatus.UNAUTHORIZED)

    service, _, up = await _run(provider, frames=[SleepFrame(sleep=0.2)])

    assert not service.is_usable
    assert any(isinstance(f, ErrorFrame) for f in up)


@pytest.mark.asyncio
async def test_extra_only_settings_update_keeps_the_session():
    """Updating extra leaves the ASR session in place, because run-task is unchanged."""
    provider = _FakeBailian()

    async with serve(
        provider.handle, "127.0.0.1", 0, process_request=provider.process_request
    ) as server:
        port = server.sockets[0].getsockname()[1]
        service = _service(port)
        await run_test(
            service,
            frames_to_send=[
                SleepFrame(sleep=0.2),
                STTUpdateSettingsFrame(delta=QwenSTTService.Settings(extra={"note": "keep"})),
                SleepFrame(sleep=0.2),
            ],
        )

    assert service._settings.extra == {"note": "keep"}
    assert len(provider.connections) == 1


@pytest.mark.asyncio
async def test_vad_model_settings_update_reconnects_with_the_new_payload():
    """Changing a run-task parameter starts a new ASR session with that value."""
    provider = _FakeBailian()

    async with serve(
        provider.handle, "127.0.0.1", 0, process_request=provider.process_request
    ) as server:
        port = server.sockets[0].getsockname()[1]
        service = _service(port)
        await run_test(
            service,
            frames_to_send=[
                SleepFrame(sleep=0.2),
                STTUpdateSettingsFrame(delta=QwenSTTService.Settings(vad_model="near_meeting_16k")),
                SleepFrame(sleep=0.2),
            ],
        )

    assert len(provider.connections) == 2
    first = provider.connections[0]["run_task"]
    second = provider.connections[1]["run_task"]
    assert first["payload"]["parameters"]["vad_model"] == "far_field_meeting_16k"
    assert second["payload"]["parameters"]["vad_model"] == "near_meeting_16k"
    assert first["header"]["task_id"] != second["header"]["task_id"]
