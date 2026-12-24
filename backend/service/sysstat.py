import psutil

try:
    import pynvml
    pynvml.nvmlInit()
    _NV = True
except Exception:
    _NV = False

psutil.cpu_percent(None)  # 첫 호출은 기준점 잡기용


def _gpus() -> list[dict]:
    if not _NV:
        return []
    out = []
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        name = pynvml.nvmlDeviceGetName(h)
        if isinstance(name, bytes):
            name = name.decode()
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        try:
            temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
        except Exception:
            temp = None
        try:
            power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000
            limit = pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000
        except Exception:
            power = limit = None
        out.append({
            "name": name,
            "vram_used": mem.used / 2**30,
            "vram_total": mem.total / 2**30,
            "util": util.gpu,
            "temp": temp,
            "power": power,
            "power_limit": limit,
        })
    return out


def read() -> dict:
    vm = psutil.virtual_memory()
    return {
        "gpus": _gpus(),
        "cpu": {"util": psutil.cpu_percent(None), "cores": psutil.cpu_count()},
        "ram": {"used": vm.used / 2**30, "total": vm.total / 2**30, "percent": vm.percent},
    }