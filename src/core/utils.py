import os   
import time
import traceback
import torch
import contextlib

from .constants import STOP_EVENT
from .state import monitor

def log(message:str):
    monitor.log.append(message)
    
def error_report(error=None, name=None):
    tag = f"{name}_" if name else ""
    path = os.path.join("error", f"error_{tag}{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000}.txt")

    body = traceback.format_exc()
    if body.strip() == "NoneType: None":
        body = ""
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{type(error).__name__ if error else ''}: {error if error else ''}\n\n{body}")
    return path

@contextlib.contextmanager
def vram_use(name, store, enabled=True):
    if not enabled:
        yield
        return

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1e9
        delta = (torch.cuda.memory_allocated() - base) / 1e9
        extra = peak - base / 1e9
        prev = store.get(name)
        if prev is None or peak >= prev["peak_gb"]:
            store[name] = {
                "peak_gb": peak,
                "delta_gb": delta,
                "extra_gb": extra,
            }

@contextlib.contextmanager
def timer(label, store: dict, sync: bool = True):
    if sync:
        torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        yield
    finally:
        if sync:
            torch.cuda.synchronize()
        store[label] = time.perf_counter() - start

import functools

def train_profiled(name, vram=False):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            use_vram = vram() if callable(vram) else vram
            with vram_use(name, monitor.vram, use_vram):
                with timer(name, monitor.timings):
                    return fn(*args, **kwargs)
        return wrapper
    return deco

def to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return obj

def gpu_clone(obj):
    if torch.is_tensor(obj):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: gpu_clone(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(gpu_clone(v) for v in obj)
    return obj

def estimate_bytes(obj):
    if torch.is_tensor(obj):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(estimate_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(estimate_bytes(v) for v in obj)
    return 0

# <-------- start threading ---------->
from threading import Thread, Lock
from typing import Callable

def thread_start(target: Callable, chunk: list = None, number: int = 1) -> list[Thread]:
    if chunk is None:
        args_list = [()] * number
    else:
        args_list = [(chunk[i::number],) for i in range(number)]

    threads = [
        Thread(target=target, args=args, name=f"{target.__name__}_{i}")
        for i, args in enumerate(args_list)
    ]
    for t in threads:
        t.start()

    return threads


# <-------- monitor stop ---------->
import sys
from functools import wraps

class Stopped(Exception):
    pass

def monitor_stop(label: str | None = None, loop: bool = True):
    def decorator(function):
        name = label or function.__name__
        code = function.__code__

        def tracer(frame, event, arg):
            if STOP_EVENT.is_set():
                raise Stopped
            return tracer if frame.f_code is code else None

        @wraps(function)
        def wrapper(*args, **kwargs):
            old = sys.gettrace()
            sys.settrace(tracer)
            try:
                if not loop:
                    return function(*args, **kwargs)
                while not STOP_EVENT.is_set():
                    if not function(*args, **kwargs):   # False면 종료
                        return False
                return True
            except Stopped:
                return False
            except Exception:
                stop_with_error(traceback.format_exc(), name)
                return False
            finally:
                sys.settrace(old)

        return wrapper
    return decorator

def monitor_error(label: str | None = None, stop_on_error: bool = True, default=False):
    def decorator(function):
        name = label or function.__name__

        @wraps(function)
        def wrapper(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except Stopped:
                raise
            except Exception:
                if stop_on_error:
                    stop_with_error(traceback.format_exc(), name)
                else:
                    error_report(traceback.format_exc(), name)
                return default

        return wrapper
    return decorator

# <-------- q ---------->
from queue import Queue, Full, Empty
from typing import Any

_stop_lock = Lock()

import sys
import traceback

def stop_with_error(message: str, name: str):
    with _stop_lock:
        if STOP_EVENT.is_set():
            return
        print(f"[STOP] {name}: {message}", file=sys.stderr, flush=True)
        try:
            error_report(message, name)
        except Exception:
            traceback.print_exc()
        STOP_EVENT.set()


def _touch(q, label, size_key_dict, size):
    now = time.monotonic()
    monitor.q_labels.setdefault(id(q), label)
    monitor.last_activity = now              # 어느 큐든 활동하면 전체 리셋
    size_key_dict[label] = size
    return now

def put(q: Queue, data, label, stall_limit) -> bool:
    start = time.monotonic()
    while not STOP_EVENT.is_set():
        try:
            q.put(data, timeout=1)
            monitor.last_put[id(q)] = _touch(q, label, monitor.q_put_size, q.qsize())
            return True
        except Full:
            monitor.q_labels.setdefault(id(q), label)
            monitor.q_put_size[label] = q.qsize()
            if time.monotonic() - max(monitor.last_activity, start) > stall_limit:
                stop_with_error(f"{label}_put: full, no activity {stall_limit}s", f"{label}_put")
                return False
    return False

def get(q: Queue, label: str, stall_limit) -> tuple[bool, Any]:
    start = time.monotonic()
    while not STOP_EVENT.is_set():
        try:
            item = q.get(timeout=1)
            monitor.last_get[id(q)] = _touch(q, label, monitor.q_get_size, q.qsize())
            return True, item
        except Empty:
            monitor.q_labels.setdefault(id(q), label)
            monitor.q_get_size[label] = q.qsize()
            if time.monotonic() - max(monitor.last_activity, start) > stall_limit:
                stop_with_error(f"{label}_get: empty, no activity {stall_limit}s", f"{label}_get")
                return False, None
    return False, None

from pathlib import PurePath

def base_id(id_) -> str:
    """'abc_12.mp4' / 'abc_12' / 'abc' / 123 -> 'abc' / 'abc' / 'abc' / '123'"""
    stem = PurePath(str(id_)).stem
    return stem.split("_", 1)[0] 

import os
from contextlib import contextmanager

@contextmanager
def thread_affinity(cores):
    prev = os.sched_getaffinity(0)       # 0 = 호출한 스레드 자신
    os.sched_setaffinity(0, cores)
    try:
        yield
    finally:
        os.sched_setaffinity(0, prev)