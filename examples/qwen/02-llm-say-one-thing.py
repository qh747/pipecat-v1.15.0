#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.evals.transport import EvalTransportParams
from pipecat.frames.frames import EndFrame, LLMContextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.qwen.llm import QwenLLMService
from pipecat.services.qwen.tts import QwenTTSService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams
from pipecat.transports.livekit.transport import LiveKitParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)


# We use lambdas to defer transport parameter creation until the transport
# type is selected at runtime.
transport_params = {
    "eval": lambda: EvalTransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "daily": lambda: DailyParams(audio_out_enabled=True),
    "livekit": lambda: LiveKitParams(audio_out_enabled=True),
    "twilio": lambda: FastAPIWebsocketParams(audio_out_enabled=True),
    "webrtc": lambda: TransportParams(audio_out_enabled=True),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    tts = QwenTTSService(
        api_key=os.environ["QWEN_API_KEY"],
        workspace_id=os.environ["QWEN_WORKSPACE_ID"],
        region="cn-beijing",
        settings=QwenTTSService.Settings(
            voice="longanhuan_v3.1",
            language="zh",
            rate=1.0,
        ),
    )

    llm = QwenLLMService(
        api_key=os.environ["QWEN_API_KEY"],
        workspace_id=os.environ["QWEN_WORKSPACE_ID"],
        region="cn-beijing",
        settings=QwenLLMService.Settings(
            model="qwen4-max",
            system_instruction="""
            你是语音对话里的助手。
            你的回答会被朗读出来，所以不要使用表情符号、项目符号，
            也不要使用其他无法被说出来的格式。
            针对用户说的话，用有创意、有帮助且简短的方式回答。""",
        ),
    )

    worker = PipelineWorker(
        Pipeline([llm, tts, transport.output()]),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    await runner.add_workers(worker)

    # Register an event handler so we can play the audio when the client joins
    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        context = LLMContext()
        context.add_message(
            {"role": "developer", "content": "用中文向用户打个招呼，简短介绍一下你自己。"}
        )
        await worker.queue_frames([LLMContextFrame(context), EndFrame()])

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
