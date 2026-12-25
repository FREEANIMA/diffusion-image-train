import torch
import torch.nn.functional as F
from src.network import Model
from src.core import con, train_profiled, monitor
from src.schema import TrainInput
from src.scheduler import sigma_scheduler

@train_profiled("ema", lambda: con.ema_optimizer_vram_check_use)
def ema_optimizer_step(model, ema, accum_step) -> None:
    if (accum_step + 1) % con.ema_update == 0:
        ema.update(model, every=con.ema_update)

@train_profiled("optimizer", lambda: con.optimizer_vram_check_use)
def optimizer_step(model, optimizer, n_samples: int) -> tuple[torch.Tensor, bool]:
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if grads:
        torch._foreach_div_(grads, n_samples)

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    if not torch.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        return grad_norm.detach(), False

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return grad_norm.detach(), True

@train_profiled("forward", lambda: con.forward_vram_check_use)
def forward(model: Model, target_image, image_sigma, sigma_1d, train_input: TrainInput):
    with torch.autocast(device_type=con.device, dtype=con.torch_dtype, enabled=con.use_amp):
        pred_v = model(
            image=image_sigma,
            sigma_1d=sigma_1d,
            text_emb=train_input.text_emb,
            H=train_input.H, W=train_input.W,
            use_checkpoint=con.use_checkpoint,
        )

        loss_image = F.mse_loss(pred_v.float(), target_image.float(), reduction="none").mean(dim=(1, 2))

    return loss_image

@train_profiled("backward", lambda: con.backward_vram_check_use)
def backward_step(loss_per_sample: torch.Tensor) -> None:
    loss_per_sample.sum().backward()

def train_one_step(model:Model, train_input:TrainInput) -> None:
    # train_one_step 첫 줄
    print("step:", train_input.image.shape, train_input.H, train_input.W, train_input.text_emb.shape, flush=True)
    B, _, _ = train_input.image.shape

    x0 = train_input.image.float()
    noise_image = torch.randn_like(x0)

    sigma = sigma_scheduler(B)
    s = torch.from_numpy(sigma).to(train_input.image.device, torch.float32).view(B, 1, 1)

    image_sigma = ((1.0 - s) * x0 + s * noise_image).to(con.torch_dtype)
    target_image = noise_image - x0

    sigma_1d = s.view(B)

    loss_image = forward(
        model=model, train_input=train_input, target_image=target_image, image_sigma=image_sigma, sigma_1d=sigma_1d
    )

    backward_step(loss_image)

    monitor.sigma_schedule.extend(sigma_1d.detach().cpu().tolist())
    monitor.image_loss.extend(
        zip(sigma.tolist(), loss_image.detach().float().cpu().tolist())
    )