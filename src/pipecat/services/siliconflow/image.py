#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""SiliconFlow image generation service implementation.

This module provides integration with SiliconFlow's image generation API for
creating images from text prompts.
"""

import asyncio
import io
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

import aiohttp
from loguru import logger
from PIL import Image

from pipecat.frames.frames import ErrorFrame, Frame, URLImageRawFrame
from pipecat.services.image_service import ImageGenService
from pipecat.services.settings import ImageGenSettings
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given


@dataclass
class SiliconFlowImageGenSettings(ImageGenSettings):
    """Settings for the SiliconFlow image generation service.

    Parameters:
        model: SiliconFlow image model identifier.
        image_size: Image resolution as ``"widthxheight"``, such as
            ``"1024x1024"``. Supported values depend on the model.
        number_of_images: Number of images to generate per prompt. Each image
            is a separate request.
        seed: Random seed for reproducible generation. ``None`` uses a random
            seed.
        negative_prompt: Text describing what not to include in generated
            images. Only some models accept it.
        num_inference_steps: Number of denoising steps. Only some models accept
            it.
        guidance_scale: How closely generation follows the prompt. Only some
            models accept it.
    """

    image_size: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    number_of_images: int | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    seed: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    negative_prompt: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    num_inference_steps: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    guidance_scale: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)

    def to_api_arguments(self, prompt: str) -> dict[str, Any]:
        """Build the image generation request body, excluding unset values."""
        args: dict[str, Any] = {"prompt": prompt}

        model = assert_given(self.model)
        if model:
            args["model"] = model

        optional = {
            "image_size": self.image_size,
            "seed": self.seed,
            "negative_prompt": self.negative_prompt,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
        }
        for key, value in optional.items():
            value = assert_given(value)
            if value is not None:
                args[key] = value

        args.update(self.extra)
        return args


class SiliconFlowImageGenService(ImageGenService):
    """SiliconFlow image generation service.

    Provides text-to-image generation through SiliconFlow's image generation
    API. Generated images are returned as URLs that expire after one hour, so
    the service downloads each image and emits it immediately.
    """

    Settings = SiliconFlowImageGenSettings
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
        """Initialize the SiliconFlow image generation service.

        Args:
            api_key: SiliconFlow API key for authentication.
            base_url: Base URL for the SiliconFlow API. Use
                ``https://api.siliconflow.com/v1`` for the international site.
            aiohttp_session: Shared aiohttp session for HTTP requests. When
                omitted, the service creates and owns its own session.
            settings: Runtime-updatable settings.
            **kwargs: Additional arguments passed to the parent ImageGenService.
        """
        default_settings = self.Settings(
            model="black-forest-labs/FLUX.1-schnell",
            image_size="1024x1024",
            number_of_images=1,
            seed=None,
            negative_prompt=None,
            num_inference_steps=None,
            guidance_scale=None,
        )

        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(settings=default_settings, **kwargs)

        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._session = aiohttp_session
        self._owns_session = aiohttp_session is None

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as the SiliconFlow image generation service supports metrics.
        """
        return True

    async def run_image_gen(self, prompt: str) -> AsyncGenerator[Frame, None]:
        """Generate images from a text prompt.

        Args:
            prompt: The text description to generate images from.

        Yields:
            Frame: Generated URLImageRawFrame objects containing the generated
                images, or ErrorFrame objects if generation fails.
        """
        logger.debug(f"Generating image from prompt: {prompt}")
        await self.start_ttfb_metrics()

        try:
            model = assert_given(self._settings.model)
            if not model:
                yield ErrorFrame("SiliconFlow image generation model must be specified")
                return

            number_of_images = assert_given(self._settings.number_of_images)
            for _ in range(number_of_images):
                payload = self._settings.to_api_arguments(prompt)

                session = self._session_or_create()
                async with session.post(
                    f"{self._base_url}/images/generations",
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                ) as response:
                    if response.status != 200:
                        message = await _error_message(response)
                        yield ErrorFrame(f"SiliconFlow API error ({response.status}): {message}")
                        return
                    data = await response.json()

                urls = [image.get("url") for image in data.get("images") or []]
                if not urls:
                    yield ErrorFrame("Image generation failed: no image returned")
                    return

                for url in urls:
                    if not url:
                        yield ErrorFrame("Image generation failed: no image URL returned")
                        return

                    async with session.get(url) as download:
                        if download.status != 200:
                            yield ErrorFrame(
                                f"Failed to download generated image ({download.status})"
                            )
                            return
                        encoded_image = await download.read()

                    image_bytes, size = await asyncio.to_thread(_decode_image, encoded_image)
                    await self.stop_ttfb_metrics()
                    yield URLImageRawFrame(url=url, image=image_bytes, size=size, format="RGB")

        except Exception as e:
            yield ErrorFrame(f"Image generation error: {str(e)}", exception=e)
        finally:
            await self.cancel_ttfb_metrics()

    async def cleanup(self):
        """Close the internal aiohttp session at teardown."""
        await super().cleanup()
        await self._close_session()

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
            # Do nothing - we're shutting down anyway
            pass
        finally:
            self._session = None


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
