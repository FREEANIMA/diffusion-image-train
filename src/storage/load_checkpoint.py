from typing import Any

import os
import torch

from src.core import monitor_error, log, con

from .hub import download_model

def load_checkpoint_bin(filename: str, path=None) -> dict[str, Any] | None:
    if path is None or not os.path.isfile(path):
        log("model_path is None -> downloading from hub")
        path = download_model(
            repo_id=con.CKPT_REPO_ID,
            filename=filename,
            local_dir=con.CKPT_LOCAL_DIR
        )

    if path is None:
        return None

    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    return ckpt

@monitor_error("load_model", stop_on_error=True, default=None)
def load_model(model, ema, optimizer) -> int | None:
    path = os.path.join(con.CKPT_LOCAL_DIR, con.MODEL_FILENAME)
    ckpt = load_checkpoint_bin(path=path, filename=con.MODEL_FILENAME)

    if ckpt is None:
        log("checkpoint not found -> skipping load")
        return 0

    model.load_state_dict(ckpt.pop("model_state_dict"))
    ema.shadow.load_state_dict(ckpt.pop("ema_state_dict"))
    optimizer.load_state_dict(ckpt.pop("optimizer_state_dict"))
    ema.step = ckpt["ema_step"]

    return ckpt["step"]