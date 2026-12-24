import torch
import torch.nn.functional as F

@torch.compile(fullgraph=True, dynamic=True)
def qk_norm_rope(q, k, wq, wk, cos, sin_s, perm, eps: float = 1e-6):
    def f(x, w):
        xf = x.float()
        r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        wf = w.float()
        return ((xf * (wf * cos) + xf[..., perm] * (wf[perm] * sin_s)) * r).to(x.dtype)
    return f(q, wq), f(k, wk)

@torch.compile(fullgraph=True, dynamic=True)
def qk_norm(q, k, wq, wk, eps: float = 1e-6):
    return (F.rms_norm(q, (q.shape[-1],), wq, eps).to(q.dtype),
            F.rms_norm(k, (k.shape[-1],), wk, eps).to(k.dtype))

@torch.compile(fullgraph=True)
def ada_ln(x, scale, shift, eps: float = 1e-6):
    xf = x.float()
    mean = xf.mean(-1, keepdim=True)
    var = (xf - mean).pow(2).mean(-1, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + eps)
    return (y * (1.0 + scale.float()) + shift.float()).to(x.dtype)


@torch.compile(fullgraph=True, dynamic=True)
def ada_rms_multi(xs, scales, shifts, eps: float = 1e-6):
    out = []
    for x, s, b in zip(xs, scales, shifts):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        out.append((y * (1.0 + s.float()) + b.float()).to(x.dtype))
    return tuple(out)

@torch.compile(fullgraph=True, dynamic=True)
def gated_residual_multi(xs, gates, outs):
    return tuple(x + g * o for x, g, o in zip(xs, gates, outs))

@torch.compile(fullgraph=True, dynamic=True)
def mlp_multi(xs, wi, bi, wo, bo):
    return tuple(
        F.linear(F.gelu(F.linear(x, a, b)), c, d)
        for x, a, b, c, d in zip(xs, wi, bi, wo, bo)
    )