#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Qwen LLM service implementation using Bailian's Chat Completions API."""

from dataclasses import dataclass
from typing import Literal

from loguru import logger

from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.openai.llm import OpenAILLMService

_CHAT_BASE_URL = "https://{workspace_id}.{region}.maas.aliyuncs.com/compatible-mode/v1"


@dataclass
class QwenLLMSettings(BaseOpenAILLMService.Settings):
    """Settings for QwenLLMService."""

    pass


class QwenLLMService(OpenAILLMService):
    """A service for interacting with Alibaba Cloud's Qwen LLM API.

    Uses Bailian's OpenAI-compatible Chat Completions endpoint. The host is
    ``https://{workspace_id}.{region}.maas.aliyuncs.com/compatible-mode/v1``.
    The API key must belong to the same region. When ``base_url`` is set, that
    URL is used instead; ``workspace_id`` is still required.
    """

    # Qwen doesn't support the "developer" message role.
    # This value is used by BaseOpenAILLMService when calling the adapter.
    supports_developer_role = False

    Settings = QwenLLMSettings
    _settings: Settings
    _requires_api_key = True

    def __init__(
        self,
        *,
        api_key: str,
        workspace_id: str,
        region: Literal[
            "cn-beijing",
            "ap-southeast-1",
            "us-east-1",
            "eu-central-1",
            "ap-northeast-1",
            "cn-hongkong",
        ] = "cn-beijing",
        base_url: str | None = None,
        model: str | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Qwen LLM service.

        Args:
            api_key: The API key for accessing Qwen's API (DashScope API key).
                The key must belong to ``region``.
            workspace_id: Bailian workspace ID, used as the endpoint's
                subdomain. Required even when ``base_url`` is set.
            region: Bailian region for the workspace host. Defaults to
                ``cn-beijing``. Allowed values are ``cn-beijing``,
                ``ap-southeast-1``, ``us-east-1``, ``eu-central-1``,
                ``ap-northeast-1``, and ``cn-hongkong``.
            base_url: Complete API base URL. When set, used instead of the
                host built from ``workspace_id`` and ``region``.
            model: The model identifier to use. Defaults to "qwen-plus".

                .. deprecated:: 0.0.105
                    Use ``settings=QwenLLMService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            **kwargs: Additional keyword arguments passed to OpenAILLMService.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(model="qwen-plus")

        # 2. Apply direct init arg overrides (deprecated)
        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model

        # 3. (No step 3, as there's no params object to apply)

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        if base_url is None:
            base_url = _CHAT_BASE_URL.format(workspace_id=workspace_id, region=region)

        super().__init__(api_key=api_key, base_url=base_url, settings=default_settings, **kwargs)
        logger.info(f"Initialized Qwen LLM service with model: {self._settings.model}")

    def create_client(self, api_key=None, base_url=None, **kwargs):
        """Create OpenAI-compatible client for Qwen API endpoint.

        Args:
            api_key: API key for authentication. If None, uses instance default.
            base_url: Base URL for the API. If None, uses instance default.
            **kwargs: Additional arguments passed to the parent client creation.

        Returns:
            An OpenAI-compatible client configured for Qwen's API.
        """
        logger.debug(f"Creating Qwen client with base URL: {base_url}")
        return super().create_client(api_key, base_url, **kwargs)
