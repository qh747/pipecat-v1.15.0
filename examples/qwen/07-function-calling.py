#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import os
import re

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


AMAP_TIMEOUT = aiohttp.ClientTimeout(total=5)
AMAP_GEOCODE_URL = "https://restapi.amap.com/v3/geocode/geo"
AMAP_PLACE_TEXT_URL = "https://restapi.amap.com/v5/place/text"
AMAP_PLACE_AROUND_URL = "https://restapi.amap.com/v5/place/around"
AMAP_DINING_TYPES = "050000"
AMAP_PAGE_SIZE = "10"
MUNICIPALITY_NAMES = {"北京", "北京市", "上海", "上海市", "天津", "天津市", "重庆", "重庆市"}
DISTRICT_SEARCH_LEVELS = {"区县", "开发区", "乡镇"}
DISTRICT_RADIUS_M = "5000"
LANDMARK_RADIUS_M = "1500"
MAX_RESTAURANT_COUNT = 5
_EXCLUDE_SPLIT = re.compile(r"[,，、]")


def _amap_text(value: object) -> str:
    if value is None or isinstance(value, list):
        return ""
    return str(value).strip()


def _is_city_place(geocode: dict) -> bool:
    level = _amap_text(geocode.get("level"))
    if level == "市":
        return True
    if level == "省":
        return _amap_text(geocode.get("province")) in MUNICIPALITY_NAMES
    return False


def _city_region(geocode: dict) -> str:
    return _amap_text(geocode.get("city")) or _amap_text(geocode.get("province"))


def _around_radius_m(geocode: dict) -> str:
    if _amap_text(geocode.get("level")) in DISTRICT_SEARCH_LEVELS:
        return DISTRICT_RADIUS_M
    return LANDMARK_RADIUS_M


def _exclude_names(exclude: str | list[str] | None) -> set[str]:
    names: set[str] = set()
    if exclude is None:
        return names
    items = exclude if isinstance(exclude, list) else _EXCLUDE_SPLIT.split(str(exclude))
    for item in items:
        name = str(item).strip()
        if name:
            names.add(name)
    return names


def _restaurant_count(count: int | None) -> int:
    try:
        value = int(count) if count is not None else 1
    except (TypeError, ValueError):
        value = 1
    return max(1, min(MAX_RESTAURANT_COUNT, value))


def _pick_pois(pois: list, excluded: set[str], count: int) -> list[dict]:
    chosen: list[dict] = []
    for poi in pois:
        name = _amap_text(poi.get("name"))
        if not name or name in excluded:
            continue
        chosen.append(poi)
        if len(chosen) >= count:
            break
    return chosen


def _poi_result(poi: dict, location: str) -> dict:
    raw_business = poi.get("business")
    business = raw_business if isinstance(raw_business, dict) else {}
    result = {
        "name": _amap_text(poi.get("name")),
        "address": _amap_text(poi.get("address")),
        "location": location,
        "source": "amap",
    }
    tag = _amap_text(business.get("tag"))
    poi_type = _amap_text(poi.get("type"))
    if tag:
        result["cuisine"] = tag
    elif poi_type:
        result["type"] = poi_type
    rating = _amap_text(business.get("rating"))
    if rating:
        result["rating"] = rating
    cost = _amap_text(business.get("cost"))
    if cost:
        result["cost"] = cost
    return result


async def _amap_get(session: aiohttp.ClientSession, url: str, params: dict[str, str]) -> dict:
    async with session.get(url, params=params, timeout=AMAP_TIMEOUT) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Amap HTTP {resp.status}")
        data = await resp.json()
    if str(data.get("status")) != "1":
        info = _amap_text(data.get("info")) or _amap_text(data.get("infocode")) or "unknown"
        raise RuntimeError(f"Amap {info}")
    return data


async def _geocode_amap(session: aiohttp.ClientSession, location: str, api_key: str) -> dict | None:
    data = await _amap_get(
        session,
        AMAP_GEOCODE_URL,
        {"address": location, "key": api_key, "output": "JSON"},
    )
    geocodes = data.get("geocodes") or []
    if not geocodes:
        return None
    geocode = geocodes[0]
    if not _amap_text(geocode.get("location")):
        return None
    return geocode


async def _search_dining_pois(
    session: aiohttp.ClientSession,
    geocode: dict,
    cuisine: str | None,
    api_key: str,
) -> list:
    params = {
        "key": api_key,
        "types": AMAP_DINING_TYPES,
        "page_size": AMAP_PAGE_SIZE,
        "show_fields": "business",
        "output": "JSON",
    }
    keyword = (cuisine or "").strip()
    if keyword:
        params["keywords"] = keyword
    if _is_city_place(geocode):
        region = _city_region(geocode)
        if not region:
            raise RuntimeError("Amap geocode missing city")
        params["region"] = region
        params["city_limit"] = "true"
        url = AMAP_PLACE_TEXT_URL
    else:
        params["location"] = _amap_text(geocode.get("location"))
        params["radius"] = _around_radius_m(geocode)
        params["sortrule"] = "weight"
        url = AMAP_PLACE_AROUND_URL
    data = await _amap_get(session, url, params)
    return data.get("pois") or []


def _restaurant_tool(recommended_names: set[str]):
    async def get_restaurant_recommendation(
        params: FunctionCallParams,
        location: str,
        cuisine: str | None = None,
        exclude: str | list[str] | None = None,
        count: int = 1,
    ):
        """按地点推荐餐厅、快餐店或咖啡店。可以一次返回多家。

        Args:
            location: 地点，可以是城市、区、商圈或地标，例如“北京”或“王府井”。
            cuisine: 可选的菜系或口味，例如“川菜”“烤鸭”“西安小吃”“咖啡”。
            exclude: 可选。已经推荐过、这次需要避开的店名。可以是一个店名、用逗号或顿号分开的多个店名，或店名列表。
            count: 这次要返回的店数，默认 1，最多 5。用户要多家时一次查完。
        """
        try:
            api_key = os.environ["AMAP_API_KEY"]
            async with aiohttp.ClientSession() as session:
                geocode = await _geocode_amap(session, location, api_key)
                if geocode is None:
                    await params.result_callback(
                        {"error": (f"找不到地点 {location}，请让用户确认地点名称，不要猜测店名。")}
                    )
                    return
                pois = await _search_dining_pois(session, geocode, cuisine, api_key)

            excluded = _exclude_names(exclude) | recommended_names
            chosen = _pick_pois(pois, excluded, _restaurant_count(count))
            if not chosen:
                detail = f"{location}附近"
                if cuisine:
                    detail += f"没有找到符合“{cuisine}”的就餐地点"
                else:
                    detail += "没有找到带店名的餐厅、快餐店或咖啡店"
                await params.result_callback(
                    {"error": f"{detail}。请让用户换个地点或条件，不要猜测店名。"}
                )
                return

            restaurants = [_poi_result(poi, location) for poi in chosen]
            for restaurant in restaurants:
                recommended_names.add(restaurant["name"])
            await params.result_callback({"restaurants": restaurants})
        except Exception as e:
            detail = str(e) or type(e).__name__
            await params.result_callback(
                {"error": f"餐厅检索暂时不可用：{detail}。请如实告诉用户稍后再试，不要猜测店名。"}
            )

    return get_restaurant_recommendation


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
    if not os.environ.get("AMAP_API_KEY"):
        raise KeyError("AMAP_API_KEY")

    stt = QwenSTTService(
        api_key=os.environ["QWEN_API_KEY"],
        workspace_id=os.environ["QWEN_WORKSPACE_ID"],
        region="cn-beijing",
        settings=QwenSTTService.Settings(
            model="qwen-audio-3.1-asr-flash-streaming",
            language=Language.ZH,
            max_sentence_silence=300,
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
            model="qwen-plus",
            system_instruction=(
                "你是一个语音对话中的有用助手。"
                "你的回答将被大声说出，因此避免使用表情符号、项目符号或其他无法朗读的格式。"
                "以富有创意、实事求是、有帮助且简短的方式回应用户所说的话。"
                "用户询问天气时必须调用 get_current_weather，询问吃饭、餐厅、快餐或咖啡时必须调用 get_restaurant_recommendation。"
                "只根据工具返回的结果回答。工具返回 error 时，如实告诉用户暂时查不到或需要确认地点，不要猜测天气或店名。"
                "用户要多家餐厅时，用一次 get_restaurant_recommendation 查完，并设置 count。"
                "用户问西安小吃时，把 cuisine 设为西安小吃。"
            ),
        ),
    )

    recommended_names: set[str] = set()
    get_restaurant_recommendation = _restaurant_tool(recommended_names)
    filler_spoken = False

    context = LLMContext(tools=[get_current_weather, get_restaurant_recommendation])
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    @user_aggregator.event_handler("on_user_turn_started")
    async def on_user_turn_started(aggregator, strategy):
        nonlocal filler_spoken
        filler_spoken = False

    @llm.event_handler("on_function_calls_started")
    async def on_function_calls_started(service, function_calls):
        nonlocal filler_spoken
        if filler_spoken:
            return
        filler_spoken = True
        await tts.queue_frame(TTSSpeakFrame("让我查一下。"))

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
