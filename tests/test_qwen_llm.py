#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for the Qwen LLM workspace endpoint."""

import pytest

from pipecat.services.qwen.llm import QwenLLMService

_WORKSPACE_ID = "llm-ws-123"


def _client_base_url(service: QwenLLMService) -> str:
    """Return the OpenAI client's base URL without a trailing slash."""
    return str(service._client.base_url).rstrip("/")


def test_default_endpoint_uses_beijing_workspace_host():
    """Omitting base_url builds the Beijing workspace Chat Completions host."""
    service = QwenLLMService(api_key="test-key", workspace_id=_WORKSPACE_ID)

    assert _client_base_url(service) == (
        f"https://{_WORKSPACE_ID}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
    )


def test_region_changes_workspace_host_subdomain():
    """A non-default region is the workspace host's region subdomain."""
    service = QwenLLMService(
        api_key="test-key",
        workspace_id=_WORKSPACE_ID,
        region="us-east-1",
    )

    assert _client_base_url(service) == (
        f"https://{_WORKSPACE_ID}.us-east-1.maas.aliyuncs.com/compatible-mode/v1"
    )


def test_explicit_base_url_is_used():
    """An explicit base_url is the client URL, and workspace_id stays required."""
    service = QwenLLMService(
        api_key="test-key",
        workspace_id=_WORKSPACE_ID,
        base_url="https://example.invalid/compatible-mode/v1",
    )

    assert _client_base_url(service) == "https://example.invalid/compatible-mode/v1"


def test_workspace_id_is_required():
    """Constructing with only an API key raises TypeError."""
    with pytest.raises(TypeError, match="workspace_id"):
        QwenLLMService(api_key="test-key")


def test_default_model_is_qwen_plus():
    """The default model stays qwen-plus."""
    service = QwenLLMService(api_key="test-key", workspace_id=_WORKSPACE_ID)

    assert service._settings.model == "qwen-plus"
