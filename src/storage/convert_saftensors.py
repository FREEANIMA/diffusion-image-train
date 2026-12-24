import os
import json
import torch
from safetensors.torch import save_file

def convert_ema_to_safetensors(ema_model_ckpt: dict, out_path: str) -> str:
    sd = {
        k: v.detach().cpu().contiguous()
        for k, v in ema_model_ckpt["ema_state_dict"].items()
        if torch.is_tensor(v)
    }
    metadata = {"config": json.dumps(ema_model_ckpt["config"], default=str)}

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    save_file(sd, out_path, metadata=metadata)
    return out_path