import threading
import time
import traceback
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.core import STOP_EVENT, monitor, log

router = APIRouter()

_lock = threading.Lock()
_starting = False
_error: str | None = None          # 마지막 시작 실패 사유
_timer: threading.Timer | None = None
_timer_end: float | None = None    # 타이머 종료 시각 (epoch 초)


class RunBody(BaseModel):
    run: Literal["start", "stop"]
    time: int = Field(0, ge=0)  # 종료 타이머(분). 0이면 타이머 없음


def _any_alive() -> bool:
    def walk(v):
        if hasattr(v, "is_alive"):
            return v.is_alive()
        if isinstance(v, dict):
            return any(walk(x) for x in list(v.values()))
        if isinstance(v, (list, tuple)):
            return any(walk(x) for x in v)
        return False

    return any(walk(v) for v in list(monitor.threads.values()))


def _cancel_timer() -> None:
    global _timer, _timer_end
    if _timer is not None:
        _timer.cancel()
        _timer = None
    _timer_end = None


def get_control() -> dict:
    """UI 새로고침 복원용 상태. run: idle | starting | running | stopping | stopped"""
    alive = _any_alive()
    if STOP_EVENT.is_set():
        run = "stopping" if alive else "stopped"
    elif _starting:
        run = "starting"
    elif alive:
        run = "running"
    else:
        run = "idle"

    remain = None
    if _timer_end is not None and run == "running":
        remain = max(0.0, _timer_end - time.time())
    return {"run": run, "timer_remaining": remain, "error": _error}


def _boot(minutes: int) -> None:
    """백그라운드: 모델 로드 + VRAM 체크 + 스레드 시작. 몇 분 걸려도 HTTP 요청과 무관."""
    global _starting, _error, _timer, _timer_end
    ok = False
    try:
        from src.engine import TrainRoot  # 호출 시점에 import: UI는 먼저 뜸
        TrainRoot().start()
        ok = True
    except Exception as e:
        log(f"start failed: {e}\n{traceback.format_exc()}")
        with _lock:
            _error = f"{type(e).__name__}: {e}"
    finally:
        with _lock:
            _starting = False

    # 타이머는 시작이 성공한 뒤에만 (기존 동작과 동일)
    if ok and minutes > 0 and not STOP_EVENT.is_set():
        with _lock:
            _cancel_timer()
            _timer = threading.Timer(minutes * 60, STOP_EVENT.set)
            _timer.daemon = True
            _timer.start()
            _timer_end = time.time() + minutes * 60


@router.post("/api/run")
def set_run(body: RunBody):
    global _starting, _error

    if body.run == "stop":
        with _lock:
            _cancel_timer()
        STOP_EVENT.set()
        return {"run": body.run, "time": body.time}

    with _lock:
        if STOP_EVENT.is_set():
            raise HTTPException(409, "정지된 뒤에는 프로세스를 다시 실행해야 시작할 수 있습니다")
        if _starting or _any_alive():
            raise HTTPException(409, "이미 실행 중입니다")
        _starting = True
        _error = None

    threading.Thread(target=_boot, args=(body.time,), daemon=True, name="boot").start()
    return {"run": "starting", "time": body.time}   # 즉시 응답