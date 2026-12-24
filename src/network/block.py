import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from .fusion import ada_rms_multi, gated_residual_multi, qk_norm_rope, qk_norm, mlp_multi
from collections import namedtuple
from torch.utils.checkpoint import checkpoint

Mod = namedtuple("Mod", "shift_msa scale_msa gate_msa shift_mlp scale_mlp gate_mlp")
QKV = namedtuple("QKV", "q k v")

# RTX PRO 6000은 FLASH_ATTENTION
# H100은 CUDNN_ATTENTION
def _sdpa(q, k, v):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):  
        return F.scaled_dot_product_attention(q, k, v)

def _sdpa_ckpt(q, k, v):
    if not torch.is_grad_enabled():      # 샘플링/추론
        return _sdpa(q, k, v)
    return checkpoint(_sdpa, q, k, v, use_reentrant=False)

class Stream(nn.Module):
    def __init__(self, hidden_size, nhead, dim_feedforward):
        super().__init__()
        self.nhead = nhead
        self.head_dim = hidden_size // nhead
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, hidden_size * 6))
        self.norm = nn.RMSNorm(hidden_size, elementwise_affine=False)
        self.qkv = nn.Linear(hidden_size, hidden_size * 3)
        self.o = nn.Linear(hidden_size, hidden_size)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.mlp_norm = nn.RMSNorm(hidden_size, elementwise_affine=False)
        self.mlp_in = nn.Linear(hidden_size, dim_feedforward)
        self.mlp_out = nn.Linear(dim_feedforward, hidden_size)

        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)

    def modulation(self, sigma_norm) -> Mod:
        return Mod(*[m[:, None] for m in self.mod(sigma_norm).chunk(6, dim=-1)])

    def qkv_heads(self, x):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        return q, k, v

class Block(nn.Module):
    def __init__(self, hidden_size, nhead, dim_feedforward, rope_dims):
        super().__init__()
        self.rope_dims = tuple(rope_dims)
        self.nhead = nhead
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // nhead

        self.image = Stream(hidden_size, nhead, dim_feedforward)
        self.text  = Stream(hidden_size, nhead, dim_feedforward)

        perm, off = [], 0
        for d in self.rope_dims:
            perm += list(range(off + d // 2, off + d)) + list(range(off, off + d // 2))
            off += d
        self.register_buffer("perm", torch.tensor(perm, dtype=torch.long), persistent=False)

    def qkv_rope(self, image_proj, text_proj, rope2d_matrix):
        cos_i, sin_i = rope2d_matrix
 
        iq, ik, iv = self.image.qkv_heads(image_proj)
        tq, tk, tv = self.text.qkv_heads(text_proj)

        iq, ik = qk_norm_rope(iq, ik, self.image.q_norm.weight, self.image.k_norm.weight, cos_i, sin_i, self.perm)
        tq, tk = qk_norm(tq, tk, self.text.q_norm.weight, self.text.k_norm.weight)

        return (tq, tk, tv), (iq, ik, iv)
    
    def joint_attention(self, image_n, text_n, rope2d_matrix):
        B, Li, D = image_n.shape
        Lt = text_n.shape[1]

        (tq, tk, tv), (iq, ik, iv) = self.qkv_rope(image_n, text_n, rope2d_matrix)

        # 시퀀스 순서: [text | image]
        Q = torch.cat([tq, iq], dim=2)
        K = torch.cat([tk, ik], dim=2)
        V = torch.cat([tv, iv], dim=2)

        o = _sdpa_ckpt(Q, K, V)

        def merge(x):
            return x.transpose(1, 2).reshape(B, x.shape[2], D)

        text_out  = merge(o[:, :, :Lt])
        image_out = merge(o[:, :, Lt:])

        return self.image.o(image_out), self.text.o(text_out)
    
    def forward(self, image_proj, text_proj, sigma_norm, rope2d_matrix):
        streams = (self.image, self.text)
        mods = (self.image.modulation(sigma_norm), self.text.modulation(sigma_norm))
        xs = (image_proj, text_proj)

        # --- attention ---
        i_n, t_n = ada_rms_multi(
            xs,
            tuple(m.scale_msa for m in mods),
            tuple(m.shift_msa for m in mods))

        attn_image, attn_text = self.joint_attention(i_n, t_n, rope2d_matrix=rope2d_matrix)

        xs = gated_residual_multi(
            xs,
            tuple(m.gate_msa for m in mods),
            (attn_image, attn_text))

        # --- mlp ---
        norms = ada_rms_multi(
            xs,
            tuple(m.scale_mlp for m in mods),
            tuple(m.shift_mlp for m in mods))

        outs = mlp_multi(
            norms,
            tuple(s.mlp_in.weight  for s in streams),
            tuple(s.mlp_in.bias    for s in streams),
            tuple(s.mlp_out.weight for s in streams),
            tuple(s.mlp_out.bias   for s in streams))
        
        image_proj, text_proj = gated_residual_multi(
            xs, tuple(m.gate_mlp for m in mods), outs)

        return image_proj, text_proj