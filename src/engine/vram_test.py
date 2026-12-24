import gc
import time

import math
import torch
import torch.nn.functional as F

from src.core import con, log, error_report, to_cpu
from src.schema.schema import ModelState, ExternalModel

GiB = 1024 ** 3
N_WARMUP = 2   # 예열 횟수 (마지막 1회만 측정)


def _zero_lr(optimizer) -> list:
    """모든 param_group의 lr을 0으로 만들고, 원래 값을 돌려준다."""
    saved = [group["lr"] for group in optimizer.param_groups]
    for group in optimizer.param_groups:
        group["lr"] = 0.0
    return saved


def _restore_lr(optimizer, saved: list):
    for group, lr in zip(optimizer.param_groups, saved):
        group["lr"] = lr


def check_vram_over(external_model: ExternalModel, model_state: ModelState) -> bool:
    latent_h = con.max_bucket_h // con.compression_ratio
    latent_w = con.max_bucket_w // con.compression_ratio
    clip = con.compression_clip
    batch = con.batch_size

    model = model_state.model
    optimizer = model_state.optimizer

    # 이어학습으로 불러온 optimizer state가 있으면 CPU로 복사해 백업
    # (GPU에 두면 VRAM 측정값이 오염되고, 참조만 담으면 step()이 같이 바꿔버린다)
    # 처음부터 학습할 때는 state가 비어 있어 None -> 복원 단계도 건너뜀
    backup = to_cpu(optimizer.state_dict()) if optimizer.state else None

    # 검사 전체 구간에서 lr은 항상 0 (예열 포함, 가중치 불변)
    saved_lr = _zero_lr(optimizer)

    # 정리 대상 변수는 먼저 None으로 선언 (중간에 예외가 나도 finally가 안전하게 동작)
    first_latent = video_latent = audio_latent = None
    text_emb = None
    video_token = audio_token = first_token = None
    noise_video = noise_audio = video = audio = None
    target_video = target_audio = None
    pred_v = pred_a = loss = None
    start = time.time()

    try:
        # first frame
        first_latent = torch.rand(batch, con.video_channels, 1, latent_h, latent_w,
                                  device=con.device, dtype=con.torch_dtype)  # B, C, 1, H, W

        # origin frame
        video_latent = torch.rand(batch, con.video_channels, clip, latent_h, latent_w,
                                  device=con.device, dtype=con.torch_dtype)  # B, C, T, H, W
        B, C, T, H, W = video_latent.shape

        # audio
        audio_latent_channels = external_model.audio_decoder.latent_channels
        assert audio_latent_channels == con.audio_channels, "audio channels is not matching"
        sr = external_model.audio_decoder.sr
        hop = external_model.audio_decoder.hop
        audio_len = math.ceil(math.ceil(con.clip_sec * sr) / hop)
        audio_latent = torch.rand(batch, con.audio_channels, audio_len,
                                  device=con.device, dtype=con.torch_dtype)  # B, C, Ta

        # text
        dummy_caption = " ".join(["a person is talking while walking on the street."] * 40)
        text_emb = external_model.text_encoder.encoder(captions=[dummy_caption] * batch)

        # input token
        video_token = video_latent.reshape(B, C, T * H * W).permute(0, 2, 1)  # B, N, C
        audio_token = audio_latent.transpose(1, 2)                            # B, Ta, C
        first_token = first_latent.reshape(B, C, H * W).permute(0, 2, 1)      # B, H*W, C

        sigma = 0.3
        sigma_1d = torch.full((batch,), sigma, device=con.device, dtype=torch.float32)
        noise_video = torch.randn_like(video_token)
        noise_audio = torch.randn_like(audio_token)

        video = (1 - sigma) * video_token + sigma * noise_video
        audio = (1 - sigma) * audio_token + sigma * noise_audio

        target_video = noise_video - video_token
        target_audio = noise_audio - audio_token

        # ── 예열 N회 + 측정 1회 ──
        # state(exp_avg, exp_avg_sq)가 이미 할당된 정상 상태의 peak를 재기 위해
        # 반복 사이에는 optimizer.state를 지우지 않는다.
        for i in range(N_WARMUP + 1):
            if i == N_WARMUP:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.time()

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", dtype=con.torch_dtype):
                pred_v, pred_a = model(
                    first_frame=first_token,
                    video=video,
                    audio=audio,
                    sigma_1d=sigma_1d,
                    text_emb=text_emb,
                    H=H, W=W, T=T,
                    use_checkpoint=con.use_checkpoint,
                )
                loss = F.mse_loss(pred_v.float(), target_video.float()) \
                     + F.mse_loss(pred_a.float(), target_audio.float())

            if not torch.isfinite(loss):
                # lr=0이어도 NaN/inf grad가 들어가면 (0 * NaN = NaN) 가중치가 오염된다
                raise RuntimeError(f"loss is not finite during vram check: {loss.item()}")

            loss.backward()
            optimizer.step()                      # lr=0 -> 가중치 불변, state만 할당됨
            optimizer.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / GiB
        reserved = torch.cuda.max_memory_reserved() / GiB
        log(f"peak VRAM allocated {peak:.2f} GiB | reserved {reserved:.2f} GiB | {time.time() - start:.2f}s")
        return True

    except Exception as e:
        error_report(e, "check_vram_test")
        return False

    finally:
        # lr 복원 (OOM이 나도 반드시 복원)
        _restore_lr(optimizer, saved_lr)
        optimizer.zero_grad(set_to_none=True)

        # 측정용 랜덤 gradient가 만든 Adam state 제거
        optimizer.state.clear()

        # 이어학습이었다면 원래 state(와 lr 등 param_groups)를 되돌림
        if backup is not None:
            optimizer.load_state_dict(backup)
            del backup

        del first_latent, video_latent, audio_latent
        del text_emb
        del video_token, audio_token, first_token
        del noise_video, noise_audio, video, audio
        del target_video, target_audio
        del pred_v, pred_a, loss
        gc.collect()
        torch.cuda.empty_cache()


def run(external_model, model_state) -> bool:
    return check_vram_over(external_model=external_model, model_state=model_state)