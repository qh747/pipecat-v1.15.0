#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import os

import aiohttp
from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.evals.transport import EvalTransportParams
from pipecat.frames.frames import LLMRunFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.qwen.llm import QwenLLMService
from pipecat.services.qwen.stt import QwenSTTService
from pipecat.services.qwen.tts import QwenTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams
from pipecat.transports.livekit.transport import LiveKitParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

WMO_DESC = {
    0: "晴",
    1: "大部晴朗",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "冻雾",
    51: "小毛毛雨",
    53: "毛毛雨",
    55: "大毛毛雨",
    56: "冻毛毛雨",
    57: "强冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "阵雨",
    81: "强阵雨",
    82: "暴雨",
    85: "阵雪",
    86: "强阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴冰雹",
    99: "强雷阵雨伴冰雹",
}


async def get_current_weather(params: FunctionCallParams, location: str, format: str = "celsius"):
    """获取指定城市的当前天气。
    Args:
        location: 城市名称，例如“北京”。
        format: 温度单位，必须是 "celsius" 或 "fahrenheit"。可根据用户所在地区推断。
    """
    unit = format.lower()
    if unit not in ("celsius", "fahrenheit"):
        unit = "celsius"
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1, "language": "zh", "format": "json"},
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                if resp.status != 200:
                    await params.result_callback(
                        {"error": "天气服务暂时不可用。请如实告诉用户稍后再试，不要猜测天气。"}
                    )
                    return
                geo = await resp.json()
            if not geo.get("results"):
                await params.result_callback(
                    {"error": f"找不到城市 {location}，请让用户确认城市名称。"}
                )
                return
            place = geo["results"][0]
            async with session.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "current": "temperature_2m,weather_code",
                    "timezone": "auto",
                },
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                if resp.status != 200:
                    await params.result_callback(
                        {"error": "天气服务暂时不可用。请如实告诉用户稍后再试，不要猜测天气。"}
                    )
                    return
                data = await resp.json()
        current = data.get("current")
        if not current:
            await params.result_callback(
                {"error": "天气服务暂时不可用。请如实告诉用户稍后再试，不要猜测天气。"}
            )
            return
        temp_c = current["temperature_2m"]
        code = current["weather_code"]
        temperature = temp_c if unit == "celsius" else round(temp_c * 9 / 5 + 32, 1)
        await params.result_callback(
            {
                "location": place.get("name", location),
                "temperature": temperature,
                "unit": unit,
                "conditions": WMO_DESC.get(code, f"未知({code})"),
                "observed_at": current["time"],
                "source": "open-meteo",
            }
        )
    except Exception as e:
        await params.result_callback(
            {"error": f"天气服务暂时不可用：{e}。请如实告诉用户稍后再试，不要猜测天气。"}
        )


async def get_restaurant_recommendation(params: FunctionCallParams, location: str):
    """获取餐厅推荐。

    Args:
        location: 城市名称，例如“北京”。
    """
    await params.result_callback({"name": "The Golden Dragon"})


# We use lambdas to defer transport parameter creation until the transport
# type is selected at runtime.
transport_params = {
    "eval": lambda: EvalTransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "daily": lambda: DailyParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "livekit": lambda: LiveKitParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "twilio": lambda: FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    stt = QwenSTTService(
        api_key=os.environ["QWEN_API_KEY"],
        workspace_id=os.environ["QWEN_WORKSPACE_ID"],
        region="cn-beijing",
        settings=QwenSTTService.Settings(
            model="qwen-audio-3.1-asr-flash-streaming",
            language=Language.ZH,
        ),
    )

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
            system_instruction=(
                "你是一个语音对话中的有用助手。"
                "你的回答将被大声说出，因此避免使用表情符号、项目符号或其他无法朗读的格式。"
                "以富有创意、实事求是、有帮助且简短的方式回应用户所说的话。"
            ),
        ),
    )

    @llm.event_handler("on_function_calls_started")
    async def on_function_calls_started(service, function_calls):
        await tts.queue_frame(TTSSpeakFrame("让我查一下。"))

    context = LLMContext(tools=[get_current_weather, get_restaurant_recommendation])
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        # Kick off the conversation.
        context.add_message({"role": "user", "content": "请向用户做自我介绍。"})
        await worker.queue_frames([LLMRunFrame()])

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
