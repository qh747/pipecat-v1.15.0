#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from loguru import logger

from pipecat.evals.transport import EvalTransportParams
from pipecat.frames.frames import (
    DataFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseStartFrame,
    OutputImageRawFrame,
    TextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.sync_parallel_pipeline import FrameOrder, SyncParallelPipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.aggregators.sentence import SentenceAggregator
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.qwen.image import QwenImageGenService
from pipecat.services.qwen.llm import QwenLLMService
from pipecat.services.qwen.tts import QwenHttpTTSService
from pipecat.services.tts_service import TextAggregationMode
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams
from pipecat.transports.livekit.transport import LiveKitParams
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)


@dataclass
class SeasonFrame(DataFrame):
    season: str

    def __str__(self):
        return f"{self.name}(season: {self.season})"


class MarkImageForPlaybackSync(FrameProcessor):
    """Marks output image frames to be synchronized with audio playback."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, OutputImageRawFrame):
            frame.sync_with_audio = True

        await self.push_frame(frame, direction)


class SeasonPrepender(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.most_recent_season = "（尚未收到季节标签）"
        self.prepend_to_next_text_frame = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, SeasonFrame):
            self.most_recent_season = frame.season
        elif self.prepend_to_next_text_frame and isinstance(frame, TextFrame):
            await self.push_frame(TextFrame(f"{self.most_recent_season}： {frame.text}"))
            self.prepend_to_next_text_frame = False
        elif isinstance(frame, LLMFullResponseStartFrame):
            self.prepend_to_next_text_frame = True
            await self.push_frame(frame)
        else:
            await self.push_frame(frame, direction)


# We use lambdas to defer transport parameter creation until the transport
# type is selected at runtime.
transport_params = {
    "eval": lambda: EvalTransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "daily": lambda: DailyParams(
        audio_out_enabled=True,
        video_out_enabled=True,
        video_out_width=1024,
        video_out_height=1024,
    ),
    "livekit": lambda: LiveKitParams(
        audio_out_enabled=True,
        video_out_enabled=True,
        video_out_width=1024,
        video_out_height=1024,
    ),
    "webrtc": lambda: TransportParams(
        audio_out_enabled=True,
        video_out_enabled=True,
        video_out_width=1024,
        video_out_height=1024,
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    """Run the Calendar Season Narration bot using WebRTC transport.

    Args:
        transport: The transport instance carrying the session.
        runner_args: Arguments controlling how the runner starts the bot.
    """
    logger.info("Starting bot")

    llm = QwenLLMService(
        api_key=os.environ["QWEN_API_KEY"],
        workspace_id=os.environ["QWEN_WORKSPACE_ID"],
        region="cn-beijing",
        settings=QwenLLMService.Settings(model="qwen4-max"),
    )

    tts = QwenHttpTTSService(
        api_key=os.environ["QWEN_API_KEY"],
        workspace_id=os.environ["QWEN_WORKSPACE_ID"],
        region="cn-beijing",
        settings=QwenHttpTTSService.Settings(
            voice="longanhuan_v3.1",
            language="zh",
            rate=1.0,
        ),
        # TOKEN mode speaks the sentence already emitted upstream. Sentence mode
        # waits for a following token, so the sync gate can open before this
        # sentence's audio exists.
        text_aggregation_mode=TextAggregationMode.TOKEN,
    )

    imagegen = QwenImageGenService(
        api_key=os.environ["QWEN_API_KEY"],
        workspace_id=os.environ["QWEN_WORKSPACE_ID"],
        settings=QwenImageGenService.Settings(
            model="qwen-image-2.1-turbo",
            size="2048*2048",
        ),
    )

    sentence_aggregator = SentenceAggregator()
    season_prepender = SeasonPrepender()

    # The last processor in each branch waits for its HTTP response.
    # QwenHttpTTSService yields this sentence's PCM before run_tts returns,
    # so the image and that audio leave together.
    pipeline = Pipeline(
        [
            llm,  # LLM
            sentence_aggregator,  # Aggregates LLM output into full sentences
            SyncParallelPipeline(  # Run pipelines in parallel aggregating the result
                [
                    imagegen,  # Generate image
                    MarkImageForPlaybackSync(),  # Mark image as needing sync w/audio during playback
                ],
                [season_prepender, tts],  # Create "season: sentence" and output audio
                frame_order=FrameOrder.PIPELINE,
            ),
            transport.output(),  # Transport output
        ]
    )

    frames = []
    for season in [
        "春季",
        "夏季",
        "秋季",
        "冬季",
    ]:
        messages: list[LLMContextMessage] = [
            {
                "role": "system",
                "content": "你是一位自然摄影日历编辑。只输出一句中文照片描述，不要任何开场白，并以中文句号结尾。",
            },
            {
                "role": "user",
                "content": f"请为{season}写一张适合做日历的自然摄影照片描述，只输出一句中文，不要前言。",
            },
        ]
        frames.append(SeasonFrame(season=season))
        frames.append(LLMContextFrame(LLMContext(messages)))

    worker = PipelineWorker(
        pipeline,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    await runner.add_workers(worker)

    # Set up transport event handlers
    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        # Start the season narration once connected
        await worker.queue_frames(frames)

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
