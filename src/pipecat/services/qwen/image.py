#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Qwen image generation service implementation.

Generates images through Bailian's synchronous Qwen-Image API.
"""

import asyncio
import io
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, Literal

import aiohttp
from PIL import Image

from pipecat.frames.frames import ErrorFrame, Frame, URLImageRawFrame
from pipecat.services.image_service import ImageGenService
from pipecat.services.settings import ImageGenSettings
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

_GENERATION_PATH = "/services/aigc/multimodal-generation/generation"


@dataclass
class QwenImageGenSettings(ImageGenSettings):
    """Settings for Qwen image generation.

    Parameters:
        model: Qwen-Image model identifier.
        size: Output resolution as ``"width*height"``, such as ``"2048*2048"``.
        n: Number of images to generate for one prompt.
        negative_prompt: Text describing what to leave out of the image.
            ``None`` omits the field.
        seed: Random seed. ``None`` omits the field.
        prompt_extend: Whether Bailian rewrites the prompt before generating.
        watermark: Whether the image carries a Qwen-Image watermark.
    """

    size: str | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    n: int | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    negative_prompt: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    seed: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    prompt_extend: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    watermark: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)

    def to_parameters(self) -> dict[str, Any]:
        """Build the parameters object for one generation request.

        ``None`` fields are omitted. Keys in ``extra`` are included. Every
        field must already be set; an unset field raises.

        Returns:
            The parameters object sent as ``parameters``.
        """
        parameters: dict[str, Any] = {}
        for key in ("size", "n", "negative_prompt", "seed", "prompt_extend", "watermark"):
            value = assert_given(getattr(self, key))
            if value is not None:
                parameters[key] = value
        parameters.update(self.extra)
        return parameters


class QwenImageGenService(ImageGenService):
    """Text-to-image generation through Bailian's Qwen-Image API.

    Posts one synchronous request per prompt to
    ``https://{workspace_id}.{region}.maas.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation``.
    The API key must belong to the same region.
    """

    Settings = QwenImageGenSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        workspace_id: str,
        region: Literal["cn-beijing", "ap-southeast-1"] = "cn-beijing",
        base_url: str | None = None,
        aiohttp_session: aiohttp.ClientSession | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Qwen image generation service.

        Args:
            api_key: Bailian API key for authentication. The key must belong
                to ``region``.
            workspace_id: Bailian workspace ID, used as the endpoint's subdomain.
            region: Bailian region for the workspace host. Defaults to
                ``cn-beijing``. The Qwen-Image API documents ``cn-beijing`` and
                ``ap-southeast-1``.
            base_url: API root ending in ``/api/v1``. When set, used instead of
                the host built from ``workspace_id`` and ``region``.
                ``workspace_id`` is still required.
            aiohttp_session: Shared aiohttp session for HTTP requests. When
                omitted, the service creates and owns its own session.
            settings: Runtime-updatable settings.
            **kwargs: Additional arguments passed to the parent ImageGenService.
        """
        default_settings = self.Settings(
            model="qwen-image-2.0-pro",
            size="2048*2048",
            n=1,
            negative_prompt=None,
            seed=None,
            prompt_extend=False,
            watermark=False,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(settings=default_settings, **kwargs)

        self._api_key = api_key
        self._workspace_id = workspace_id
        self._region = region
        self._base_url = base_url.rstrip("/") if base_url else None
        self._session = aiohttp_session
        self._owns_session = aiohttp_session is None

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Qwen image generation supports metrics.
        """
        return True

    async def run_image_gen(self, prompt: str) -> AsyncGenerator[Frame, None]:
        """Generate images from a text prompt.

        Args:
            prompt: The text description to generate images from.

        Yields:
            URLImageRawFrame objects containing the generated images, or an
            ErrorFrame when generation or download fails.
        """
        await self.start_ttfb_metrics()
        try:
            try:
                async for frame in self._generate(prompt):
                    yield frame
            except Exception as e:
                yield ErrorFrame(f"Image generation error: {e}", exception=e)
        finally:
            await self.cancel_ttfb_metrics()

    async def _generate(self, prompt: str) -> AsyncGenerator[Frame, None]:
        payload = {
            "model": assert_given(self._settings.model),
            "input": {"messages": [{"role": "user", "content": [{"text": prompt}]}]},
            "parameters": self._settings.to_parameters(),
        }
        session = self._session_or_create()
        async with session.post(
            self._generation_url(),
            json=payload,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        ) as response:
            if response.status != 200:
                message = await _error_message(response)
                yield ErrorFrame(f"Qwen image generation error ({response.status}): {message}")
                return
            data = await response.json()

        if isinstance(data, dict) and data.get("message") and not _image_urls(data):
            yield ErrorFrame(str(data["message"]))
            return

        urls = _image_urls(data)
        if not urls:
            yield ErrorFrame("Image generation failed: no image returned")
            return

        for url in urls:
            async with session.get(url) as download:
                if download.status != 200:
                    yield ErrorFrame(f"Failed to download generated image ({download.status})")
                    return
                encoded_image = await download.read()
            image_bytes, size = await asyncio.to_thread(_decode_image, encoded_image)
            await self.stop_ttfb_metrics()
            yield URLImageRawFrame(url=url, image=image_bytes, size=size, format="RGB")

    async def cleanup(self):
        """Close the internal aiohttp session at teardown."""
        await super().cleanup()
        await self._close_session()

    def _generation_url(self) -> str:
        root = self._base_url or (
            f"https://{self._workspace_id}.{self._region}.maas.aliyuncs.com/api/v1"
        )
        return f"{root}{_GENERATION_PATH}"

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


def _image_urls(data: dict) -> list[str]:
    """Return every image URL in a Qwen-Image response."""
    urls: list[str] = []
    output = data.get("output") if isinstance(data, dict) else None
    choices = output.get("choices") if isinstance(output, dict) else None
    for choice in choices or []:
        message = choice.get("message") if isinstance(choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        for item in content or []:
            url = item.get("image") if isinstance(item, dict) else None
            if url:
                urls.append(url)
    return urls


def _decode_image(encoded_image: bytes) -> tuple[bytes, tuple[int, int]]:
    """Decode an image to RGB bytes, as output transports render RGB video."""
    image = Image.open(io.BytesIO(encoded_image)).convert("RGB")
    return image.tobytes(), image.size


async def _error_message(response: aiohttp.ClientResponse) -> str:
    """Return the error message from a failed API response."""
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
