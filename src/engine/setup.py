import torch
import torch.distributed as dist
import bitsandbytes as bnb

from src.core import con, log
from src.network import Model
from src.storage import load_model
from src.network import EMA
from src.schema.schema import ModelState

def count_params(model: torch.nn.Module) -> tuple[int, int, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**3
    return total, trainable, size_gb

def log_model_info(model: torch.nn.Module) -> None:
    total, trainable, size_gb = count_params(model)
    log(
        f"Params: total={total / 1e6:.2f}M "
        f"({total / 1e9:.3f}B), "
        f"trainable={trainable / 1e6:.2f}M, "
        f"size={size_gb:.2f}GB ({con.torch_dtype})"
    )
    for name, module in model.named_children():
        n = sum(p.numel() for p in module.parameters())
        log(f"  {name}: {n / 1e6:.2f}M ({n / total * 100:.1f}%)")

def is_main_process() -> bool:
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0

def setup() -> ModelState:
    model = Model(
        hidden_size=con.hidden_size,
        nhead=con.nhead,
        num_layers=con.num_layers,
        sigma_emb_hz=con.sigma_emb_hz,
        rope_hz=con.rope_hz,
        sigma_scale=con.sigma_scale,
        text_encoder_hidden_size=con.text_encoder_hidden_size,
        pos_scale=con.pos_scale,
        head_dim_h=con.head_dim_h,
        head_dim_w=con.head_dim_w,
        image_channels=con.image_channels
    ).to(device=con.device, dtype=con.torch_dtype)

    if is_main_process():
        log_model_info(model)

    optimizer = bnb.optim.AdamW8bit(
        model.parameters(),
        lr=con.lr,
        weight_decay=con.weight_decay,
        betas=(0.9, 0.999),
    )
    
    ema = EMA(model=model, decay=con.ema_decay, device="cpu")
    accum_step = load_model(model=model, optimizer=optimizer, ema=ema)

    return ModelState(
        model=model,
        optimizer=optimizer,
        ema=ema,
        accum_step=accum_step,
    )