from diffusers import AutoencoderDC
from PIL import Image
import torch
import gc
from src.core import con

# FLUX	black-forest-labs/FLUX.1-dev (vae 서브폴더)	8×	16
# DC-AE 32×	mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers	32×	32
# DC-AE 64×	mit-han-lab/dc-ae-f64c128-in-1.0-diffusers	64×	128

class ImageDecoder():
    def __init__(self, init_device="cuda", model_name="mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers", device="cuda", dtype=torch.bfloat16, console=None):
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.init_device = init_device

        self.vae = self.download_flux_vae()
        
        if console is not None:
            console.put("vae complete")

    def download_flux_vae(self):
        vae = AutoencoderDC.from_pretrained(
            self.model_name,
            torch_dtype=self.dtype
        )

        vae.eval()
        vae.requires_grad_(False)
        vae.to(self.init_device)

        return vae

    @torch.no_grad()
    def encoder(self, img, chunk_size=8):
        img = img.to(device=self.device, dtype=self.dtype, non_blocking=True)

        if img.min() >= 0.0 and img.max() <= 1.0:
            img = img * 2.0 - 1.0

        latents = []
        for i in range(0, img.shape[0], chunk_size):
            chunk = img[i:i+chunk_size]
            latent = self.vae.encode(chunk).latent
            latents.append(latent)

        return torch.cat(latents, dim=0)

    @staticmethod
    def _tensor_to_pils(img_tensor: torch.Tensor) -> list[Image.Image]:
        img = img_tensor.detach().float().cpu()
        if img.dim() == 3:                # (C, H, W) → (1, C, H, W)
            img = img.unsqueeze(0)

        img = (img.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        img = img.permute(0, 2, 3, 1).numpy()      # (B, H, W, C)

        if img.shape[-1] == 1:
            img = img.repeat(3, axis=-1)

        return [Image.fromarray(a) for a in img]

    @torch.no_grad()
    def decoder(self, latent, chunk_size=8) -> list[Image.Image]:
        latent = latent.to(device=self.device, dtype=self.dtype, non_blocking=True)

        images = []
        for i in range(0, latent.shape[0], chunk_size):
            chunk = latent[i:i+chunk_size]
            decoded = self.vae.decode(chunk).sample
            images.append(decoded)

        images = torch.cat(images, dim=0)

        # [-1, 1] -> [0, 1]
        images = (images * 0.5 + 0.5).clamp(0.0, 1.0)

        # tensor -> list[PIL.Image]
        return self._tensor_to_pils(images)

    def to_cpu(self):
        self.vae.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        return self

    def to_gpu(self):
        self.vae.to(con.device)
        return self