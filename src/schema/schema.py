import torch
from dataclasses import dataclass
from src.external import TextEncoder, ImageDecoder
from src.network import Model, EMA

@dataclass
class MappingType():
    image: torch.Tensor
    file_names: list
    caption_map: dict

@dataclass
class TrainInput():
    image: torch.Tensor
    text_emb: torch.Tensor
    H: int
    W: int

@dataclass
class SamplingInput():
    image : torch.Tensor
    prompt : str
    H: int
    W: int
    B : int
    cfg : float
    steps: int

@dataclass
class ModelState():
    model: Model
    optimizer: torch.optim.Optimizer
    ema: EMA
    accum_step: int

@dataclass
class ExternalModel():
    image_decoder: ImageDecoder
    text_encoder: TextEncoder