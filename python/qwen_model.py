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


class Attention(nn.Module):
    def __init__(self, dim=896, n_heads=14, n_kv=2):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.D = dim // n_heads
        self.q_proj = nn.Linear(dim, n_heads * self.D)
        self.k_proj = nn.Linear(dim, n_kv * self.D)
        self.v_proj = nn.Linear(dim, n_kv * self.D)
        self.o_proj = nn.Linear(n_heads * self.D, dim, bias=False)

    def forward(self, x, position):
        B, N, _ = x.shape
        q = self.q_proj(x).view(B, N, self.n_heads, self.D).transpose(1, 2)
        k = self.k_proj(x).view(B, N, self.n_kv, self.D).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.n_kv, self.D).transpose(1, 2)
        q = rope(q, position)
        k = rope(k, position)
        groups = self.n_heads // self.n_kv
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        out = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(B, N, self.n_heads * self.D)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, dim=896, hidden=4864):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, dim=896):
        super().__init__()
        self.input_layernorm = RMSNorm(dim)
        self.self_attn = Attention(dim)
        self.post_attention_layernorm = RMSNorm(dim)
        self.mlp = MLP(dim)

    def forward(self, x, position):
        x = x + self.self_attn(self.input_layernorm(x), position)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen(nn.Module):
    def __init__(self, vocab=151936, dim=896, n_layers=24):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([Block(dim) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)

    def forward(self, ids, position):
        x = self.embed_tokens(ids)
        for layer in self.layers:
            x = layer(x, position)
        x = self.norm(x)
        return x @ self.embed_tokens.weight.T
