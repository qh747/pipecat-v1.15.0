#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for SiliconFlowImageGenService request and response handling."""

import io
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from pipecat.frames.frames import ErrorFrame, URLImageRawFrame
from pipecat.services.siliconflow.image import SiliconFlowImageGenService

IMAGE_URL = "https://example.com/image.png"


def _png_bytes(mode: str = "RGB", size: tuple[int, int] = (64, 32)) -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, "red").save(buffer, "PNG")
    return buffer.getvalue()


def _context(response: MagicMock) -> MagicMock:
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=response)
    context.__aexit__ = AsyncMock(return_value=None)
    return context


def _mock_post(
    session: MagicMock,
    *,
    status: int = 200,
    data: dict | None = None,
    text: str = "",
) -> MagicMock:
    response = MagicMock()
    response.status = status
    response.json = AsyncMock(return_value=data or {})
    response.text = AsyncMock(return_value=text)
    session.post.return_value = _context(response)
    return response


def _mock_get(session: MagicMock, image: bytes | None = None, *, status: int = 200) -> MagicMock:
    response = MagicMock()
    response.status = status
    response.read = AsyncMock(return_value=image or _png_bytes())
    session.get.return_value = _context(response)
    return response


def _service(session: MagicMock, **settings) -> SiliconFlowImageGenService:
    return SiliconFlowImageGenService(
        api_key="test-key",
        aiohttp_session=session,
        settings=SiliconFlowImageGenService.Settings(**settings) if settings else None,
    )


def _image_response() -> dict:
    return {"images": [{"url": IMAGE_URL}], "seed": 1}


async def _frames(service: SiliconFlowImageGenService) -> list:
    return [frame async for frame in service.run_image_gen("a red square")]


@pytest.mark.asyncio
async def test_posts_expected_payload_and_headers():
    """The default request sends the model, prompt, and image size."""
    session = MagicMock()
    _mock_post(session, data=_image_response())
    _mock_get(session)

    await _frames(_service(session))

    session.post.assert_called_once()
    args, kwargs = session.post.call_args
    assert args[0] == "https://api.siliconflow.cn/v1/images/generations"
    assert kwargs["json"] == {
        "model": "black-forest-labs/FLUX.1-schnell",
        "prompt": "a red square",
        "image_size": "1024x1024",
    }
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"


@pytest.mark.asyncio
async def test_forwards_configured_settings():
    """Explicitly configured settings reach the request body."""
    session = MagicMock()
    _mock_post(session, data=_image_response())
    _mock_get(session)

    await _frames(
        _service(
            session,
            seed=7,
            negative_prompt="blurry",
            num_inference_steps=8,
            guidance_scale=3.5,
        )
    )

    payload = session.post.call_args.kwargs["json"]
    assert payload["seed"] == 7
    assert payload["negative_prompt"] == "blurry"
    assert payload["num_inference_steps"] == 8
    assert payload["guidance_scale"] == 3.5


@pytest.mark.asyncio
async def test_forwards_extra_settings():
    """Settings that have no declared field pass through unchanged."""
    session = MagicMock()
    _mock_post(session, data=_image_response())
    _mock_get(session)

    await _frames(_service(session, extra={"cfg": 4.0, "output_format": "jpeg"}))

    payload = session.post.call_args.kwargs["json"]
    assert payload["cfg"] == 4.0
    assert payload["output_format"] == "jpeg"


@pytest.mark.asyncio
async def test_generates_one_request_per_image():
    """number_of_images makes that many requests, each yielding an image."""
    session = MagicMock()
    _mock_post(session, data=_image_response())
    _mock_get(session)

    frames = await _frames(_service(session, number_of_images=2))

    assert len(frames) == 2
    assert all(isinstance(frame, URLImageRawFrame) for frame in frames)
    assert session.post.call_count == 2


@pytest.mark.asyncio
async def test_downloads_and_decodes_image():
    """The generated image is downloaded and emitted as an RGB frame."""
    session = MagicMock()
    _mock_post(session, data=_image_response())
    _mock_get(session)

    frames = await _frames(_service(session))

    assert len(frames) == 1
    frame = frames[0]
    assert isinstance(frame, URLImageRawFrame)
    assert frame.url == IMAGE_URL
    assert frame.size == (64, 32)
    assert frame.format == "RGB"
    assert len(frame.image) == 64 * 32 * 3
    session.get.assert_called_once_with(IMAGE_URL)


@pytest.mark.asyncio
async def test_converts_alpha_images_to_rgb():
    """Images with an alpha channel are emitted as RGB."""
    session = MagicMock()
    _mock_post(session, data=_image_response())
    _mock_get(session, _png_bytes("RGBA"))

    frames = await _frames(_service(session))

    assert frames[0].format == "RGB"
    assert len(frames[0].image) == 64 * 32 * 3


@pytest.mark.asyncio
async def test_reports_api_error_with_status_and_message():
    """A failed request yields an error with the status and API message."""
    session = MagicMock()
    _mock_post(
        session,
        status=429,
        data={"code": 20012, "message": "rate limited"},
    )

    frames = await _frames(_service(session))

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "429" in frames[0].error
    assert "rate limited" in frames[0].error


@pytest.mark.asyncio
async def test_reports_error_when_response_has_no_image():
    """A response without images yields an error."""
    session = MagicMock()
    _mock_post(session, data={"images": []})

    frames = await _frames(_service(session))

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)


@pytest.mark.asyncio
async def test_reports_download_failure():
    """A failed image download yields an error."""
    session = MagicMock()
    _mock_post(session, data=_image_response())
    _mock_get(session, status=500)

    frames = await _frames(_service(session))

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "500" in frames[0].error


@pytest.mark.asyncio
async def test_reports_exceptions():
    """A transport exception is reported as an error frame."""
    session = MagicMock()
    session.post.side_effect = RuntimeError("boom")

    frames = await _frames(_service(session))

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "boom" in frames[0].error
