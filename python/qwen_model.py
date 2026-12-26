import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        mean_sq = x.pow(2).mean(dim=-1, keepdim=True)
        rms = torch.sqrt(mean_sq + self.eps)
        return x / rms * self.weight

def rope(x, position, base=1000000.0):
    B, H, N, D = x.shape
    half = D // 2
    i = torch.arange(half, dtype=torch.float32, device=x.device)
    theta = base ** (-2 * i / D)
    angles = position[:, None].float() * theta[None, :]
    x1, x2 = x[:, :, :, :half], x[:, :, :, half:]
    cos, sin = torch.cos(angles), torch.sin(angles)
    return torch.cat([x1 * cos - x2 * sin,
                      x1 * sin + x2 * cos], dim=-1)
