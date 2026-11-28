import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU_MLP(nn.Module):
    def __init__(self,d,h):
        super().__init__();
        self.gate = nn.Linear(d,h,bias=False)
        self.up = nn.Linear(d,h,bias=False)
        self.down = nn.Linear(h,d,bias=False)

    def forward(self,x):
        a = self.gate(x)
        b = self.up(x)
        return self.down(F.silu(a) * b)
if __name__ == "__main__":
    # ---- 1. the tiny example from before: check the middle step
    a = torch.tensor([2.0, 0.0, -2.0])
    b = torch.tensor([1.0, 3.0, 4.0])
    print("bent A:     ", F.silu(a))
    print("bent A × B: ", F.silu(a) * b)

    # ---- 2. a whole MLP, with a real model's sizes (Qwen2.5-0.5B)
    d, h = 896, 4864
    mlp = SwiGLU_MLP(d, h)
    x = torch.randn(2, 8, d)                        # 2 sentences, 8 tokens each
    out = mlp(x)
    print("input shape: ", x.shape, "  output shape:", out.shape)
    print("parameters:  ", sum(p.numel() for p in mlp.parameters()))
