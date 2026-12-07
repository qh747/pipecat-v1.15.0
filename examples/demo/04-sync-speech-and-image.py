#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import os
from dataclasses import dataclass

import aiohttp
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
from pipecat.services.cartesia.tts import CartesiaHttpTTSService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.siliconflow.image import SiliconFlowImageGenService
from pipecat.services.tts_service import TextAggregationMode
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams
from pipecat.transports.livekit.transport import LiveKitParams
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)


@dataclass
class SeasonFrame(DataFrame):
    season: str

    def __str__(self):
        return f"{self.name}(month: {self.season})"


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

    # Create an HTTP session for API calls
    async with aiohttp.ClientSession() as session:
        llm = OpenAILLMService(
            model=os.environ["OPENAI_MODEL_NAME"], api_key=os.environ["OPENAI_API_KEY"]
        )

        tts = CartesiaHttpTTSService(
            api_key=os.environ["CARTESIA_API_KEY"],
            # Use Chinese voice
            settings=CartesiaHttpTTSService.Settings(
                voice=os.environ.get("CARTESIA_VOICE_ID", "86e30c1d-714b-4074-a1f2-1cb6b552fb49"),
                language=Language.ZH,
            ),
            # No need to aggregate by sentences (the default), as we already know we're getting full sentences
            # (Otherwise the service will unnecessarily wait for follow-up input to confirm the sentence is complete,
            #  which, sadly, actually breaks the synchronization mechanism)
            text_aggregation_mode=TextAggregationMode.TOKEN,
        )

        imagegen = SiliconFlowImageGenService(
            api_key=os.environ["SILICONFLOW_API_KEY"],
            base_url=os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
            aiohttp_session=session,
            settings=SiliconFlowImageGenService.Settings(
                model=os.environ.get("SILICONFLOW_MODEL", "Kwai-Kolors/Kolors"),
            ),
        )

        sentence_aggregator = SentenceAggregator()
        season_prepender = SeasonPrepender()

        # With `SyncParallelPipeline` we synchronize audio and images by pushing
        # them basically in order (e.g. I1 A1 A1 A1 I2 A2 A2 A2 A2 I3 A3). To do
        # that, each pipeline runs concurrently and `SyncParallelPipeline` will
        # wait for the input frame to be processed.
        #
        # We use `FrameOrder.PIPELINE` so that each synchronized batch of output
        # frames is pushed in the order the pipelines are listed: image first,
        # then audio. This ensures the transport receives the image before the
        # audio frames it should accompany.
        #
        # Note that `SyncParallelPipeline` requires the last processor in each
        # of the pipelines to be synchronous. In this case, we use
        # `FalImageGenService` and `CartesiaHttpTTSService` which make HTTP
        # requests and wait for the response.
        pipeline = Pipeline(
            [
                llm,  # LLM
                sentence_aggregator,  # Aggregates LLM output into full sentences
                SyncParallelPipeline(  # Run pipelines in parallel aggregating the result
                    [
                        imagegen,  # Generate image
                        MarkImageForPlaybackSync(),  # Mark image as needing sync w/audio during playback
                    ],
                    [season_prepender, tts],  # Create "Month: sentence" and output audio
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
            # Start the month narration once connected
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
