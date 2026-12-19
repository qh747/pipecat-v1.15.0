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


OSM_HEADERS = {"User-Agent": "pipecat-qwen-function-calling-example/1.0"}
MAP_TIMEOUT = aiohttp.ClientTimeout(total=10)
PHOTON_SEARCH_URL = "https://photon.komoot.io/api/"
PHOTON_REVERSE_URL = "https://photon.komoot.io/reverse"
DINING_AMENITIES = ("restaurant", "fast_food", "cafe")
GENERIC_PLACE_NAMES = {"餐厅", "饭店", "咖啡", "咖啡馆", "咖啡店", "快餐"}
NON_DINING_NAME_MARKERS = ("办事处", "公司", "政府")
CUISINE_TAGS = {
    "川菜": ("sichuan", "szechuan"),
    "四川菜": ("sichuan", "szechuan"),
    "火锅": ("hotpot",),
    "咖啡": ("coffee_shop", "coffee"),
    "咖啡馆": ("coffee_shop", "coffee"),
    "粤菜": ("cantonese",),
    "日料": ("japanese", "sushi"),
    "日本菜": ("japanese", "sushi"),
    "寿司": ("sushi",),
    "烧烤": ("barbecue", "bbq"),
    "面": ("noodle",),
    "面条": ("noodle",),
    "披萨": ("pizza",),
    "清真": ("halal",),
    "素食": ("vegetarian", "vegan"),
}
CUISINE_NAME_ALIASES = {
    "川菜": ("川菜", "四川", "Sichuan", "Szechuan"),
    "四川菜": ("川菜", "四川", "Sichuan", "Szechuan"),
    "火锅": ("火锅", "涮肉", "涮锅"),
    "咖啡": ("咖啡",),
    "咖啡馆": ("咖啡",),
}


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in text)


def _search_radius_km(place: dict) -> float:
    place_type = place.get("type") or ""
    if place_type in {"city", "county", "state", "country"}:
        return 3.0
    if place_type in {"district", "locality"}:
        return 2.0
    return 0.8


def _display_name(tags: dict) -> str:
    for key in ("name:zh", "name:zh-Hans", "name"):
        value = tags.get(key)
        if value:
            return value
    return ""


def _has_chinese_name(tags: dict) -> bool:
    if tags.get("name:zh") or tags.get("name:zh-Hans"):
        return True
    return _has_cjk(tags.get("name") or "")


def _is_specific_name(tags: dict) -> bool:
    name = _display_name(tags)
    if not name or name in GENERIC_PLACE_NAMES:
        return False
    return not any(marker in name for marker in NON_DINING_NAME_MARKERS)


def _address(tags: dict) -> str | None:
    street = tags.get("addr:street")
    number = tags.get("addr:housenumber")
    if street and number:
        return f"{street}{number}号"
    return street or tags.get("addr:full")


def _matches_cuisine(tags: dict, cuisine: str) -> bool:
    needle = cuisine.strip()
    if not needle:
        return True
    names = " ".join(
        value
        for value in (tags.get("name"), tags.get("name:zh"), tags.get("name:zh-Hans"))
        if value
    )
    if needle in names:
        return True
    lowered = names.lower()
    if any(alias.lower() in lowered for alias in CUISINE_NAME_ALIASES.get(needle, ())):
        return True
    osm_cuisine = (tags.get("cuisine") or "").lower()
    if needle.lower() in osm_cuisine:
        return True
    if any(tag in osm_cuisine for tag in CUISINE_TAGS.get(needle, ())):
        return True
    return needle in ("咖啡", "咖啡馆", "咖啡店") and tags.get("amenity") == "cafe"


def _feature_tags(feature: dict) -> dict:
    props = feature.get("properties") or {}
    extra = props.get("extra") or {}
    tags = {
        "name": props.get("name"),
        "amenity": props.get("osm_value") if props.get("osm_key") == "amenity" else None,
        "cuisine": extra.get("cuisine"),
        "addr:street": props.get("street"),
        "addr:housenumber": props.get("housenumber"),
    }
    return {key: value for key, value in tags.items() if value}


def _named_elements(elements: list) -> list:
    return [element for element in elements if _is_specific_name(element.get("tags") or {})]


def _pick_place(elements: list, cuisine: str | None, exclude: str | None) -> dict | None:
    candidates = _named_elements(elements)
    if cuisine:
        candidates = [
            element
            for element in candidates
            if _matches_cuisine(element.get("tags") or {}, cuisine)
        ]
    if exclude:
        candidates = [
            element
            for element in candidates
            if _display_name(element.get("tags") or {}) != exclude
            and (element.get("tags") or {}).get("name") != exclude
        ]
    chinese = [element for element in candidates if _has_chinese_name(element.get("tags") or {})]
    chosen = chinese or candidates
    return chosen[0] if chosen else None


async def _geocode_place(session: aiohttp.ClientSession, location: str) -> dict | None:
    async with session.get(
        PHOTON_SEARCH_URL,
        params={"q": location, "limit": 1},
        headers=OSM_HEADERS,
        timeout=MAP_TIMEOUT,
    ) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Photon HTTP {resp.status}")
        data = await resp.json()
    features = data.get("features") or []
    if not features:
        return None
    feature = features[0]
    coordinates = (feature.get("geometry") or {}).get("coordinates") or []
    if len(coordinates) < 2:
        return None
    props = feature.get("properties") or {}
    return {
        "lon": coordinates[0],
        "lat": coordinates[1],
        "type": props.get("type"),
        "name": props.get("name") or location,
        "city": props.get("city") or props.get("name") or location,
    }


def _in_place_area(feature: dict, place: dict, location: str) -> bool:
    props = feature.get("properties") or {}
    haystack = " ".join(
        value
        for value in (
            props.get("city"),
            props.get("district"),
            props.get("name"),
            props.get("state"),
        )
        if value
    )
    needles = [location, place.get("name") or "", place.get("city") or ""]
    return any(needle and needle in haystack for needle in needles)


async def _search_cuisine_places(
    session: aiohttp.ClientSession,
    cuisine: str,
    location: str,
    place: dict,
) -> list:
    queries = [f"{cuisine} {location}"]
    mapped = CUISINE_TAGS.get(cuisine.strip())
    if mapped:
        queries.append(f"{mapped[0]} {location}")
    elements = []
    seen = set()
    for query in queries:
        async with session.get(
            PHOTON_SEARCH_URL,
            params={
                "q": query,
                "limit": 10,
                "lat": place["lat"],
                "lon": place["lon"],
            },
            headers=OSM_HEADERS,
            timeout=MAP_TIMEOUT,
        ) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Photon HTTP {resp.status}")
            data = await resp.json()
        for feature in data.get("features") or []:
            props = feature.get("properties") or {}
            if props.get("osm_key") != "amenity" or props.get("osm_value") not in DINING_AMENITIES:
                continue
            if not _in_place_area(feature, place, location):
                continue
            key = (props.get("osm_type"), props.get("osm_id"), props.get("name"))
            if key in seen:
                continue
            seen.add(key)
            tags = _feature_tags(feature)
            if mapped and not tags.get("cuisine"):
                tags["cuisine"] = mapped[0]
            elements.append({"tags": tags})
    return elements


async def _fetch_nearby_places(
    session: aiohttp.ClientSession, latitude: float, longitude: float, radius_km: float
) -> list:
    params = [
        ("lat", str(latitude)),
        ("lon", str(longitude)),
        ("limit", "50"),
        ("radius", str(radius_km)),
        *(("osm_tag", f"amenity:{amenity}") for amenity in DINING_AMENITIES),
    ]
    async with session.get(
        PHOTON_REVERSE_URL,
        params=params,
        headers=OSM_HEADERS,
        timeout=MAP_TIMEOUT,
    ) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Photon HTTP {resp.status}")
        data = await resp.json()
    return [{"tags": _feature_tags(feature)} for feature in data.get("features") or []]


async def get_restaurant_recommendation(
    params: FunctionCallParams,
    location: str,
    cuisine: str | None = None,
    exclude: str | None = None,
):
    """按地点推荐一家餐厅、快餐店或咖啡店。

    Args:
        location: 地点，可以是城市、区、商圈或地标，例如“北京”或“王府井”。
        cuisine: 可选的菜系或口味，例如“川菜”“烤鸭”“咖啡”。
        exclude: 可选。上一轮已经推荐过、这次需要避开的店名。
    """
    try:
        async with aiohttp.ClientSession() as session:
            place = await _geocode_place(session, location)
            if place is None:
                await params.result_callback(
                    {"error": (f"找不到地点 {location}，请让用户确认地点名称，不要猜测店名。")}
                )
                return

            latitude = float(place["lat"])
            longitude = float(place["lon"])
            radius_km = _search_radius_km(place)
            elements = await _fetch_nearby_places(session, latitude, longitude, radius_km)
            if not _named_elements(elements):
                elements = await _fetch_nearby_places(session, latitude, longitude, radius_km * 2)
            if cuisine and _pick_place(elements, cuisine, exclude) is None:
                elements = elements + await _search_cuisine_places(
                    session, cuisine, location, place
                )

        chosen = _pick_place(elements, cuisine, exclude)
        if chosen is None:
            detail = f"{location}附近"
            if cuisine:
                detail += f"没有找到符合“{cuisine}”的就餐地点"
            else:
                detail += "没有找到带店名的餐厅、快餐店或咖啡店"
            await params.result_callback(
                {"error": f"{detail}。请让用户换个地点或条件，不要猜测店名。"}
            )
            return

        tags = chosen.get("tags") or {}
        result = {
            "name": _display_name(tags),
            "location": place.get("name") or location,
            "source": "openstreetmap",
        }
        if tags.get("cuisine"):
            result["cuisine"] = tags["cuisine"]
        address = _address(tags)
        if address:
            result["address"] = address
        await params.result_callback(result)
    except Exception as e:
        detail = str(e) or type(e).__name__
        await params.result_callback(
            {"error": f"餐厅检索暂时不可用：{detail}。请如实告诉用户稍后再试，不要猜测店名。"}
        )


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
                "用户询问天气时必须调用 get_current_weather，询问吃饭、餐厅、快餐或咖啡时必须调用 get_restaurant_recommendation。"
                "只根据工具返回的结果回答。工具返回 error 时，如实告诉用户暂时查不到或需要确认地点，不要猜测天气或店名。"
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
