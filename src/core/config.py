
from dataclasses import dataclass, fields
import torch

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}

@dataclass(kw_only=True)
class ModelSettings:
    hidden_size: int
    nhead: int
    num_layers: int
    text_encoder_hidden_size: int
    sigma_emb_hz: int
    rope_hz: int
    sigma_scale: int
    pos_scale:float
    image_channels: int
    head_dim_h: int
    head_dim_w: int
    
@dataclass(kw_only=True)
class EmaSettings:
    ema_decay: float
    ema_warmup_steps: int
    ema_update: int
    
@dataclass(kw_only=True)
class TrainSettings:
    batch_size: int
    accum_batch: int
    weight_decay: float
    lr: float
    drop_prob: float
    use_amp: bool
    use_compile: bool
    use_checkpoint: bool
    dynamic: bool
    device: str
    dtype: str
    enabled: bool
    forward_vram_check_use:bool
    backward_vram_check_use:bool
    optimizer_vram_check_use:bool
    ema_optimizer_vram_check_use:bool
    model_save_time : int
    ema_model_save: int
    overfit:bool
    overfit_filename:str
    filter_list:list
    
@dataclass(kw_only=True)
class LatentInit:
    compression_ratio: int

@dataclass(kw_only=True)
class ValidataionSettings:
    sample_steps: int
    cfg_scale: float
    validation_every: int
    upload: bool

@dataclass(kw_only=True)
class SigmaSettings:
    low_sigma: float
    high_sigma: float
    function_sigma: str

@dataclass(kw_only=True)
class BatchLoaderSettings:
    num_streams: int
    batch_q_size: int
    bucket_q_size: int
    stall_limit:int

@dataclass(kw_only=True)
class PathConfig:
    # REPO
    CKPT_REPO_ID: str
    CACH_REPO_ID: str
    META_REPO_ID: str
    LOG_REPO_ID: str

    IMAGE_NSFW:bool
    
    # FILE NAME
    MODEL_FILENAME: str
    EMA_FILENAME: str
    SAFETENSORS_NAME: str

    # DIR
    LOG_DIR: str
    ERROR_REPORT: str
    META_LOCAL_DIR:str
    CKPT_LOCAL_DIR: str
    EXTERNAL_WEIGHTS_DIR: str
    

@dataclass(kw_only=True)
class FineTuning:
    init_prompt: str

@dataclass(kw_only=True)
class CaptionSettings:
    MAX_NEW_TOKENS : int 

@dataclass(kw_only=True)
class Config(PathConfig, BatchLoaderSettings, SigmaSettings, ValidataionSettings, TrainSettings, EmaSettings, ModelSettings, FineTuning, LatentInit, CaptionSettings):
    def __post_init__(self):
        if self.dtype not in DTYPES:
            raise ValueError(f"unknown dtype: {self.dtype}")

    @property
    def torch_dtype(self) -> torch.dtype:
        return DTYPES[self.dtype]