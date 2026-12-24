import os
import time
import threading

import torch

from src.core import gpu_clone, to_cpu, log, con, monitor
from src.network import Model


def _tensor_bytes(obj) -> int:
    if torch.is_tensor(obj):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_bytes(v) for v in obj)
    return 0


class SaveDeadlineExceeded(Exception):
    pass


class _DeadlineFile:
    """write() 호출마다 마감을 확인하는 파일 래퍼."""
    def __init__(self, f, deadline):
        self._f = f
        self._deadline = deadline

    def write(self, b):
        if self._deadline is not None and time.time() >= self._deadline:
            raise SaveDeadlineExceeded("model_save deadline exceeded")
        return self._f.write(b)

    def __getattr__(self, name):          # flush, tell, seek 등은 그대로 위임
        return getattr(self._f, name)


def atomic_save(data, path, label=None, deadline=None):
    tmp_path = path + ".tmp"
    stop = threading.Event()

    if deadline is not None and time.time() >= deadline:
        raise SaveDeadlineExceeded(f"deadline exceeded before {os.path.basename(path)}")

    # 저장할 텐서 크기로 예상 총량 계산 (없으면 이전 파일 크기로 대체)
    expected = _tensor_bytes(data)
    if not expected:
        try:
            expected = os.path.getsize(path)
        except OSError:
            expected = 0

    def _poll():
        while not stop.wait(0.5):
            try:
                monitor.save_bytes = os.path.getsize(tmp_path)
            except OSError:
                pass

    monitor.save_file = os.path.basename(path)
    monitor.save_bytes = 0
    monitor.save_bytes_total = expected
    poller = threading.Thread(target=_poll, daemon=True)
    poller.start()

    try:
        with open(tmp_path, "wb") as f:
            torch.save(data, _DeadlineFile(f, deadline))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        size = os.path.getsize(path)
        monitor.save_bytes = size
        monitor.save_bytes_total = size      # 완료 시 100%로 맞춤
        log(f"saved {path} ({size / 1e6:.1f}MB)")

    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        # torch.save가 콜백 예외를 RuntimeError 등으로 감싸 올리는 경우 대비
        if (deadline is not None and time.time() >= deadline
                and not isinstance(e, SaveDeadlineExceeded)):
            raise SaveDeadlineExceeded("model_save deadline exceeded") from e
        raise
    finally:
        stop.set()
        poller.join(timeout=1)


def snapshot_checkpoint(model: Model, ema, accum_step, optimizer,
                        on_gpu=False, ema_model_save=False) -> tuple[dict, dict | None]:
    copy = gpu_clone if on_gpu else to_cpu

    model_cfg = {
        "hidden_size": con.hidden_size,
        "nhead": con.nhead,
        "num_layers": con.num_layers,
        "text_encoder_hidden_size": con.text_encoder_hidden_size,
        "sigma_emb_hz": con.sigma_emb_hz,
        "rope_hz": con.rope_hz,
        "sigma_scale": con.sigma_scale,
        "video_pos_scale": con.video_pos_scale,
        "audio_pos_scale": con.audio_pos_scale,
        "video_channels": con.video_channels,
        "audio_channels": con.audio_channels,
    }

    model_ckpt = {
        "step": accum_step,
        "model_state_dict": copy(model.state_dict()),
        "optimizer_state_dict": copy(optimizer.state_dict()),
        "ema_state_dict": copy(ema.shadow.state_dict()),
        "ema_step": ema.step,
        "config": model_cfg,
    }

    ema_model_ckpt = None
    if ema_model_save:
        ema_model_ckpt = {
            "ema_state_dict": model_ckpt["ema_state_dict"],
            "config": model_cfg,
        }

    if on_gpu and torch.cuda.is_available():
        torch.cuda.current_stream().synchronize()

    return model_ckpt, ema_model_ckpt

def model_save(model_ckpt, ema_model_ckpt=None, on_stage=None,
               deadline=None) -> tuple[str, str | None]:
    """ema_model_ckpt가 None이면 EMA는 저장하지 않는다."""
    model_path = os.path.join(con.CKPT_LOCAL_DIR, con.MODEL_FILENAME)

    if on_stage:
        on_stage("save model")
    atomic_save(model_ckpt, model_path, deadline=deadline)

    ema_model_path = None
    if ema_model_ckpt is not None:
        if on_stage:
            on_stage("save ema")
        ema_model_path = os.path.join(con.CKPT_LOCAL_DIR, con.EMA_FILENAME)
        atomic_save(ema_model_ckpt, ema_model_path, deadline=deadline)

    return model_path, ema_model_path