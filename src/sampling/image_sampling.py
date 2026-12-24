import torch
import gc
from PIL import Image
from src.core import con, error_report
from src.network import Model, patchify2d, unpatchify2d
from src.schema import SamplingInput, ExternalModel
from src.scheduler import sample_sigma_scheduler

class ImageSampling():
    def __init__(self, model: Model, external_model: ExternalModel):
        self.model = model
        self.external_model = external_model

    @torch.no_grad()
    def forward(self, sampling_input: SamplingInput, sigma_1d, image_sigma, uncond_emb, cond_emb) -> torch.Tensor:
        image_in = image_sigma.to(con.torch_dtype)
        sigma_1d = sigma_1d.to(torch.float32)
        H, W = sampling_input.H, sampling_input.W

        with torch.amp.autocast(device_type=con.device, dtype=con.torch_dtype, enabled=con.use_amp):
            cond_v = self.model(image=image_in, sigma_1d=sigma_1d, text_emb=cond_emb, H=H, W=W)

            if sampling_input.cfg == 1:
                return cond_v.float()

            uncond_v = self.model(image=image_in, sigma_1d=sigma_1d, text_emb=uncond_emb, H=H, W=W)

        cond_v, uncond_v = cond_v.float(), uncond_v.float()
        return uncond_v + sampling_input.cfg * (cond_v - uncond_v)

    @torch.inference_mode()
    def sampling(self, sampling_input: SamplingInput) -> list[Image.Image] | None:
        try:
            self.model.eval()
            B, H, W = sampling_input.B, sampling_input.H, sampling_input.W

            self.external_model.text_encoder.to_gpu()
            text_emb = self.external_model.text_encoder.encoder(
                [con.init_prompt] * B + [sampling_input.prompt] * B
            )
            self.external_model.text_encoder.to_cpu()
            uncond_emb, cond_emb = text_emb.chunk(2)

            image_latent = patchify2d(torch.randn(
                B, con.image_channels, H, W,
                device=con.device, dtype=torch.float32
            ))

            sigmas = sample_sigma_scheduler(sampling_input.steps)
            for i in range(sampling_input.steps):
                s, n_s = float(sigmas[i]), float(sigmas[i + 1])
                sigma_1d = torch.full((B,), s, device=con.device, dtype=torch.float32)

                pred_velocity = self.forward(
                    sampling_input=sampling_input,
                    image_sigma=image_latent, sigma_1d=sigma_1d,
                    uncond_emb=uncond_emb, cond_emb=cond_emb,
                )
                image_latent = image_latent + (n_s - s) * pred_velocity

            del pred_velocity, text_emb, uncond_emb, cond_emb
            torch.cuda.empty_cache()

            image_token = unpatchify2d(image_latent, H, W)
            del image_latent

            self.external_model.image_decoder.to_gpu()
            images = self.external_model.image_decoder.decoder(image_token)
            self.external_model.image_decoder.to_cpu()
            del image_token

            return images

        except Exception as e:
            error_report(e)
            return None

        finally:
            gc.collect()
            torch.cuda.empty_cache()