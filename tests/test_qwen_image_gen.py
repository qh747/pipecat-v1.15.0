#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for QwenImageGenService request and response handling."""

import io
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from pipecat.frames.frames import ErrorFrame, URLImageRawFrame
from pipecat.services.qwen.image import QwenImageGenService

_WORKSPACE_ID = "image-ws-123"


def test_workspace_id_is_required():
    """Constructing with only an API key raises TypeError."""
    with pytest.raises(TypeError, match="workspace_id"):
        QwenImageGenService(api_key="test-key")


def _context(response: MagicMock) -> MagicMock:
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=response)
    context.__aexit__ = AsyncMock(return_value=None)
    return context


def _mock_post(session: MagicMock, *, status: int = 200, data: dict | None = None) -> None:
    response = MagicMock()
    response.status = status
    response.json = AsyncMock(return_value=data or {})
    response.text = AsyncMock(return_value="")
    session.post.return_value = _context(response)


def _service(session: MagicMock, **kwargs) -> QwenImageGenService:
    return QwenImageGenService(
        api_key="test-key",
        workspace_id=_WORKSPACE_ID,
        aiohttp_session=session,
        **kwargs,
    )


async def _frames(service: QwenImageGenService, prompt: str = "a red square") -> list:
    return [frame async for frame in service.run_image_gen(prompt)]


@pytest.mark.asyncio
async def test_default_request_posts_documented_body():
    """A default generation posts the Beijing workspace URL and the documented body."""
    session = MagicMock()
    _mock_post(session, data={"output": {"choices": []}})

    await _frames(_service(session))

    session.post.assert_called_once()
    args, kwargs = session.post.call_args
    assert args[0] == (
        "https://image-ws-123.cn-beijing.maas.aliyuncs.com"
        "/api/v1/services/aigc/multimodal-generation/generation"
    )
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert kwargs["json"] == {
        "model": "qwen-image-2.0-pro",
        "input": {
            "messages": [
                {"role": "user", "content": [{"text": "a red square"}]},
            ]
        },
        "parameters": {
            "size": "2048*2048",
            "n": 1,
            "prompt_extend": False,
            "watermark": False,
        },
    }


@pytest.mark.asyncio
async def test_singapore_region_uses_singapore_host():
    """The Singapore region is the workspace host's region label."""
    session = MagicMock()
    _mock_post(session, data={"output": {"choices": []}})

    await _frames(_service(session, region="ap-southeast-1"))

    url = session.post.call_args.args[0]
    assert url == (
        "https://image-ws-123.ap-southeast-1.maas.aliyuncs.com"
        "/api/v1/services/aigc/multimodal-generation/generation"
    )


def test_base_url_still_requires_workspace_id():
    """workspace_id stays required when base_url replaces the host."""
    with pytest.raises(TypeError, match="workspace_id"):
        QwenImageGenService(api_key="test-key", base_url="https://example.invalid/api/v1")


@pytest.mark.asyncio
async def test_base_url_replaces_api_root():
    """base_url replaces the workspace API root and keeps the generation path."""
    session = MagicMock()
    _mock_post(session, data={"output": {"choices": []}})

    await _frames(_service(session, base_url="https://example.invalid/api/v1/"))

    assert session.post.call_args.args[0] == (
        "https://example.invalid/api/v1/services/aigc/multimodal-generation/generation"
    )


@pytest.mark.asyncio
async def test_set_prompt_controls_reach_parameters():
    """A negative prompt, seed, and prompt rewrite flag are sent when set."""
    session = MagicMock()
    _mock_post(session, data={"output": {"choices": []}})

    await _frames(
        _service(
            session,
            settings=QwenImageGenService.Settings(
                negative_prompt="blurry",
                seed=7,
                prompt_extend=True,
            ),
        )
    )

    parameters = session.post.call_args.kwargs["json"]["parameters"]
    assert parameters["negative_prompt"] == "blurry"
    assert parameters["seed"] == 7
    assert parameters["prompt_extend"] is True


@pytest.mark.asyncio
async def test_extra_settings_join_parameters():
    """Keys with no declared field are sent inside parameters."""
    session = MagicMock()
    _mock_post(session, data={"output": {"choices": []}})

    await _frames(
        _service(session, settings=QwenImageGenService.Settings(extra={"style": "<auto>"}))
    )

    assert session.post.call_args.kwargs["json"]["parameters"]["style"] == "<auto>"


def _png_bytes(mode: str = "RGB", size: tuple[int, int] = (64, 32)) -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, "red").save(buffer, "PNG")
    return buffer.getvalue()


def _mock_get(session: MagicMock, image: bytes | None = None, *, status: int = 200) -> None:
    response = MagicMock()
    response.status = status
    response.read = AsyncMock(return_value=image or _png_bytes())
    session.get.return_value = _context(response)


def _image_response(*urls: str) -> dict:
    return {
        "output": {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": [{"image": url} for url in urls],
                    },
                }
            ]
        }
    }


@pytest.mark.asyncio
async def test_downloads_every_image_as_rgb():
    """Each image URL is downloaded and emitted as an RGB frame."""
    session = MagicMock()
    _mock_post(
        session,
        data=_image_response("https://example.com/one.png", "https://example.com/two.png"),
    )
    _mock_get(session, _png_bytes("RGBA", (64, 32)))

    frames = await _frames(_service(session))

    assert [frame.url for frame in frames] == [
        "https://example.com/one.png",
        "https://example.com/two.png",
    ]
    assert all(isinstance(frame, URLImageRawFrame) for frame in frames)
    assert frames[0].format == "RGB"
    assert frames[0].size == (64, 32)
    assert len(frames[0].image) == 64 * 32 * 3
    assert [call.args[0] for call in session.get.call_args_list] == [
        "https://example.com/one.png",
        "https://example.com/two.png",
    ]


@pytest.mark.asyncio
async def test_http_error_becomes_error_frame():
    """A failed request yields an error with the status and API message."""
    session = MagicMock()
    _mock_post(session, status=429, data={"code": "Throttling", "message": "rate limited"})

    frames = await _frames(_service(session))

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "429" in frames[0].error
    assert "rate limited" in frames[0].error


@pytest.mark.asyncio
async def test_api_error_body_becomes_error_frame():
    """A response that carries code and message yields that message."""
    session = MagicMock()
    _mock_post(session, data={"code": "InvalidParameter", "message": "n must be 1"})

    frames = await _frames(_service(session))

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "n must be 1" in frames[0].error


@pytest.mark.asyncio
async def test_missing_image_url_becomes_error_frame():
    """A successful response with no image URL yields an error."""
    session = MagicMock()
    _mock_post(session, data={"output": {"choices": [{"message": {"content": [{}]}}]}})

    frames = await _frames(_service(session))

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)


@pytest.mark.asyncio
async def test_download_failure_becomes_error_frame():
    """A failed image download yields an error with the status."""
    session = MagicMock()
    _mock_post(session, data=_image_response("https://example.com/one.png"))
    _mock_get(session, status=500)

    frames = await _frames(_service(session))

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "500" in frames[0].error


@pytest.mark.asyncio
async def test_transport_exception_becomes_error_frame():
    """A transport exception is reported as an error frame."""
    session = MagicMock()
    session.post.side_effect = RuntimeError("boom")

    frames = await _frames(_service(session))

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "boom" in frames[0].error
