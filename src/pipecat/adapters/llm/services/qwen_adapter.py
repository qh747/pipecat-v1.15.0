#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Qwen LLM adapter for Pipecat.

Bailian's Chat Completions API continues a thought only when the original
``reasoning_content`` is on the assistant message. This adapter copies that
text from the context's Qwen thought onto the following assistant message.
"""

from typing import cast

from openai.types.chat import ChatCompletionMessageParam

from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.processors.aggregators.llm_context import LLMContextMessage, LLMSpecificMessage


class QwenLLMAdapter(OpenAILLMAdapter):
    """Adapter that places a Qwen thought on the following assistant message.

    A Qwen thought is an ``LLMSpecificMessage`` whose ``llm`` is ``"qwen"``
    and whose ``message`` is a dict with ``type`` ``"thought"`` and a string
    ``text``. That text is copied onto the next standard assistant message
    as ``reasoning_content``. Several thoughts before one assistant message
    are joined in order. The thought itself is left out of the request, and
    a thought with no following assistant message is omitted. An assistant
    message with no preceding thought has no ``reasoning_content`` key. The
    context is not modified.
    """

    @property
    def id_for_llm_specific_messages(self) -> str:
        """Get the identifier used in LLMSpecificMessage instances for Qwen.

        Returns:
            The string ``"qwen"``.
        """
        return "qwen"

    def _from_universal_context_messages(
        self,
        messages: list[LLMContextMessage],
        *,
        convert_developer_to_user: bool,
    ) -> list[ChatCompletionMessageParam]:
        """Convert context messages, folding Qwen thoughts into assistant messages.

        Args:
            messages: Universal context messages, including Qwen thoughts.
            convert_developer_to_user: If True, convert "developer"-role messages
                to "user"-role messages. Forwarded to the parent adapter.

        Returns:
            OpenAI-shaped messages. Thought messages are omitted. Assistant
            messages that follow a thought carry its text as ``reasoning_content``.
        """
        converted = super()._from_universal_context_messages(
            messages, convert_developer_to_user=convert_developer_to_user
        )
        result: list[ChatCompletionMessageParam] = []
        pending: list[str] = []
        for original, item in zip(messages, converted, strict=True):
            thought = _qwen_thought_text(original)
            if thought is not None:
                pending.append(thought)
                continue
            if pending and _is_standard_assistant(original):
                item = cast(
                    ChatCompletionMessageParam,
                    {**item, "reasoning_content": "".join(pending)},
                )
                pending = []
            result.append(item)
        return result


def _qwen_thought_text(message: LLMContextMessage) -> str | None:
    """Return a Qwen thought's text, or None when the message is not one."""
    if not isinstance(message, LLMSpecificMessage) or message.llm != "qwen":
        return None
    body = message.message
    if not isinstance(body, dict) or body.get("type") != "thought":
        return None
    text = body.get("text")
    if not isinstance(text, str):
        return None
    return text


def _is_standard_assistant(message: LLMContextMessage) -> bool:
    """Return whether this is a standard assistant message."""
    return not isinstance(message, LLMSpecificMessage) and message.get("role") == "assistant"
