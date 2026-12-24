import torch

# latent shape
# B, C, T, H, W -> B, N, C
def patchify3d(x: torch.Tensor) -> torch.Tensor:
    B, C, T, H, W = x.shape
    x = x.reshape(B, C, T*H*W)
    x = x.transpose(1, 2).contiguous()
    return x

# input shape B, T*H*W, C -> B, C, T, H, W
def unpatchify3d(x: torch.Tensor, T: int, H: int, W: int) -> torch.Tensor:
    B, N, C = x.shape
    assert N == T * H * W
    x = x.reshape(B, T, H, W, C)
    x = x.permute(0, 4, 1, 2, 3).contiguous()

    return x

# input shape B, C, H, W -> B, H*W, C
def patchify2d(x: torch.Tensor) -> torch.Tensor:
    B, C, H, W = x.shape
    x = x.reshape(B, C, H*W)
    x = x.transpose(1, 2).contiguous()
    return x

# input shape B, H*W, C -> B, C, H, W
def unpatchify2d(x: torch.Tensor, H: int, W: int) -> torch.Tensor:
    B, N, C = x.shape
    assert N == H * W
    x = x.reshape(B, H, W, C)
    x = x.permute(0, 3, 1, 2).contiguous()

    return x