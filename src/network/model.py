import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint

from .sinusoidal_pos_emb import SinusoidalPosEmb
from .block import Block
from .rope import Rope2D
from .fusion import ada_ln

class Model(nn.Module):
    def __init__(self, hidden_size, nhead, num_layers, pos_scale, sigma_emb_hz, image_channels, rope_hz, sigma_scale, text_encoder_hidden_size, head_dim_h, head_dim_w):
        super().__init__()
        dim_feedforward  = 3 * hidden_size
        self.sigma_scale = sigma_scale
        self.rope_hz     = rope_hz

        assert hidden_size % nhead == 0
        assert head_dim_h + head_dim_w == hidden_size // nhead
        self.rope_dims = (head_dim_h, head_dim_w)

        self.text_projection = nn.Linear(text_encoder_hidden_size, hidden_size)
        self.image_projection = nn.Linear(image_channels, hidden_size)
        self.sigma_projection = SinusoidalPosEmb(hidden_size,  sigma_emb_hz)

        self.rope2d = Rope2D(rope_hz=rope_hz, pos_scale=pos_scale, head_dim_h=head_dim_h, head_dim_w=head_dim_w)

        self.sigma_mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )
        self.sigma_norm = nn.LayerNorm(hidden_size)

        self.blocks = nn.ModuleList([
            Block(
                hidden_size=hidden_size,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                rope_dims=self.rope_dims
            )
            for _ in range(num_layers)
        ])

        self.image_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.image_final_mod = nn.Linear(hidden_size, hidden_size * 2)

        self.output_image_proj = nn.Linear(hidden_size, image_channels)

        nn.init.zeros_(self.image_final_mod.weight)
        nn.init.zeros_(self.image_final_mod.bias)

    def forward(self, image:torch.Tensor, sigma_1d:torch.Tensor,  text_emb:torch.Tensor, H, W, use_checkpoint=False) -> torch.Tensor:
        
        text_proj = self.text_projection(text_emb)
        image_proj = self.image_projection(image)

        sigma_1d = sigma_1d.to(device=image_proj.device, dtype=torch.float32)
        sigma_emb  = self.sigma_projection(sigma_1d * self.sigma_scale)
        sigma_norm = self.sigma_norm(self.sigma_mlp(sigma_emb))

        rope2d_matrix = self.rope2d.forward(H=H, W=W, device=image_proj.device)

        for block in self.blocks:
            if use_checkpoint:
                image_proj, text_proj = checkpoint.checkpoint(
                    block, image_proj, text_proj, sigma_norm, rope2d_matrix,
                    use_reentrant=False,
                )
            else:
                image_proj, text_proj = block(
                    image_proj, text_proj, sigma_norm, rope2d_matrix,
                    )
                
        image_shift, image_scale = self.image_final_mod(sigma_norm).chunk(2, dim=-1)

        image_final = ada_ln(image_proj, image_scale[:, None], image_shift[:, None])
        pred_velocity = self.output_image_proj(image_final)

        return pred_velocity