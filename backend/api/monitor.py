import asyncio
import json
import math
import time
from collections import deque

from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse

from backend.api.set_run import get_control
from backend.service import read as read_system
from src.core import monitor

router = APIRouter()


def _clean(v):
    """JSON 직렬화 가능하게 변환. NaN/inf는 None, tensor/numpy 스칼라는 파이썬 값으로."""
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, deque)):
        return [_clean(x) for x in v]
    if hasattr(v, "item"):
        try:
            return _clean(v.item())
        except Exception:
            pass
    return str(v)


def _flatten_threads(threads: dict) -> dict:
    """Thread 객체 / list / dict / bool 을 {이름: 생존여부} 로 평탄화."""
    out = {}

    def walk(name, v):
        if hasattr(v, "is_alive"):
            out[name] = bool(v.is_alive())
        elif isinstance(v, dict):
            for k, x in v.items():
                walk(f"{name}.{k}", x)
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                walk(getattr(x, "name", None) or f"{name}_{i}", x)
        else:
            out[name] = bool(v)

    for k, v in threads.items():
        walk(str(k), v)
    return out


def _snapshot() -> dict:
    for _ in range(5):
        try:
            return monitor.snapshot()
        except RuntimeError:
            time.sleep(0.005)
    return {}


def _payload() -> dict:
    snap = _snapshot()
    snap["threads"] = _flatten_threads(snap.get("threads", {}))
    data = _clean(snap)
    try:
        data["control"] = _clean(get_control())
    except Exception as e:
        data["control"] = None
        data["control_error"] = str(e)
    try:
        data["system"] = _clean(read_system())
    except Exception as e:
        data["system"] = None
        data["system_error"] = str(e)
    data["ts"] = time.time()
    return data


@router.get("/api/get_data")
def send_data():
    """1회성 조회 (디버그/폴백용)."""
    return _payload()


@router.get("/api/stream")
async def stream(request: Request, interval: int = Query(1000, ge=200, le=60000)):
    async def gen():
        try:
            yield "retry: 2000\n\n"

            while not await request.is_disconnected():
                try:
                    body = json.dumps(_payload(), allow_nan=False)
                except Exception as e:
                    body = json.dumps({"ts": time.time(), "error": str(e)})

                yield f"data: {body}\n\n"
                await asyncio.sleep(interval / 1000)

        except asyncio.CancelledError:
            raise
        finally:
            pass

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )