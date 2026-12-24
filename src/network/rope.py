import torch
import torch.nn as nn

def _cos_sin(pos, inv_freq):
    f = torch.outer(pos, inv_freq)
    f = torch.cat((f, f), dim=-1)
    return f.cos(), f.sin()

def _sgn(dims, device):
    s = []
    for d in dims:
        h = d // 2
        s += [-1.0] * h + [1.0] * h
    return torch.tensor(s, device=device, dtype=torch.float32)

class Rope3D(nn.Module):
    def __init__(self, rope_hz, pos_scale, head_dim_t, head_dim_h, head_dim_w):
        super().__init__()
        self.rope_hz = rope_hz
        self.pos_scale = pos_scale
        self.head_dim_t = head_dim_t
        self.head_dim_h = head_dim_h
        self.head_dim_w = head_dim_w

    @torch.no_grad()
    def forward(self, T: int, H: int, W: int, device):
        with torch.autocast(device_type=device.type, enabled=False):
            def get_inv_freq(d):
                return 1.0 / (self.rope_hz ** (
                    torch.arange(0, d, 2, device=device, dtype=torch.float32) / d
                ))

            inv_freq_t = get_inv_freq(self.head_dim_t)
            inv_freq_h = get_inv_freq(self.head_dim_h)
            inv_freq_w = get_inv_freq(self.head_dim_w)

            s = self.pos_scale

            t_idx = (torch.arange(T, device=device, dtype=torch.float32) * s)[:, None, None].expand(T, H, W).reshape(-1)
            h_idx = (torch.arange(H, device=device, dtype=torch.float32) * s)[None, :, None].expand(T, H, W).reshape(-1)
            w_idx = (torch.arange(W, device=device, dtype=torch.float32) * s)[None, None, :].expand(T, H, W).reshape(-1)

            cos_t, sin_t = _cos_sin(t_idx, inv_freq_t)
            cos_h, sin_h = _cos_sin(h_idx, inv_freq_h)
            cos_w, sin_w = _cos_sin(w_idx, inv_freq_w)

            cos = torch.cat((cos_t, cos_h, cos_w), dim=-1)[None, None]
            sin = torch.cat((sin_t, sin_h, sin_w), dim=-1)[None, None]
            sin = sin * _sgn((self.head_dim_t, self.head_dim_h, self.head_dim_w), device)

        return cos, sin

class Rope2D(nn.Module):
    def __init__(self, rope_hz, pos_scale, head_dim_h, head_dim_w):
        super().__init__()
        self.rope_hz = rope_hz
        self.pos_scale = pos_scale
        self.head_dim_h = head_dim_h
        self.head_dim_w = head_dim_w

    @torch.no_grad()
    def forward(self, H: int, W: int, device):
        with torch.autocast(device_type=device.type, enabled=False):
            def get_inv_freq(d):
                return 1.0 / (self.rope_hz ** (
                    torch.arange(0, d, 2, device=device, dtype=torch.float32) / d
                ))

            inv_freq_h = get_inv_freq(self.head_dim_h)
            inv_freq_w = get_inv_freq(self.head_dim_w)

            s = self.pos_scale

            h_idx = (torch.arange(H, device=device, dtype=torch.float32) * s)[:, None].expand(H, W).reshape(-1)
            w_idx = (torch.arange(W, device=device, dtype=torch.float32) * s)[None, :].expand(H, W).reshape(-1)

            cos_h, sin_h = _cos_sin(h_idx, inv_freq_h)
            cos_w, sin_w = _cos_sin(w_idx, inv_freq_w)

            cos = torch.cat((cos_h, cos_w), dim=-1)[None, None]
            sin = torch.cat((sin_h, sin_w), dim=-1)[None, None]
            sin = sin * _sgn((self.head_dim_h, self.head_dim_w), device)

        return cos, sin
    
class Rope1D(nn.Module):
    def __init__(self, rope_hz, pos_scale, head_dim_t, head_dim_h, head_dim_w, head_dim):
        super().__init__()
        assert head_dim_t % 2 == 0
        assert head_dim_t <= head_dim

        self.rope_hz = rope_hz
        self.pos_scale = pos_scale
        self.head_dim_t = head_dim_t
        self.head_dim = head_dim
        self.head_dim_h = head_dim_h
        self.head_dim_w = head_dim_w

    @torch.no_grad()
    def forward(self, N: int, device):
        with torch.autocast(device_type=device.type, enabled=False):
            inv_freq = 1.0 / (self.rope_hz ** (
                torch.arange(
                    0, self.head_dim_t, 2,
                    device=device,
                    dtype=torch.float32
                ) / self.head_dim_t
            ))

            pos = torch.arange(N, device=device, dtype=torch.float32) * self.pos_scale

            c, s = _cos_sin(pos, inv_freq)

            cos = torch.cat((
                c,
                torch.ones(N, self.head_dim - self.head_dim_t, device=device)
            ), dim=-1)[None, None]

            sin = torch.cat((
                s,
                torch.zeros(N, self.head_dim - self.head_dim_t, device=device)
            ), dim=-1)[None, None]
            sin = sin * _sgn((self.head_dim_t, self.head_dim_h, self.head_dim_w), device)   # 추가

        return cos, sin