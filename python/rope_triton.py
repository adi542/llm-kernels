import torch
import triton
import triton.language as tl


def rope_tables(position, D, base=1e6):
    half = D // 2
    i = torch.arange(half, dtype=torch.float32, device=position.device)
    theta = base ** (-2 * i / D)
    angles = position[:, None].float() * theta[None, :]
    return torch.cos(angles), torch.sin(angles)


@triton.jit
def rope_kernel(x_ptr, y_ptr, cos_ptr, sin_ptr, N, HALF: tl.constexpr, ROWS: tl.constexpr):
    bh = tl.program_id(axis=0)                     # which head, over all sentences
    tile = tl.program_id(axis=1)                   # which group of tokens
    n = tile * ROWS + tl.arange(0, ROWS)           # their positions
    cols = tl.arange(0, HALF)
    mask = (n[:, None] < N) & (cols[None, :] < HALF)

    start = (bh * N + n[:, None]) * 2 * HALF + cols[None, :]
    t = n[:, None] * HALF + cols[None, :]

    x1 = tl.load(x_ptr + start, mask=mask, other=0.0)
    x2 = tl.load(x_ptr + start + HALF, mask=mask, other=0.0)
    c = tl.load(cos_ptr + t, mask=mask, other=0.0)
    s = tl.load(sin_ptr + t, mask=mask, other=0.0)

    tl.store(y_ptr + start, x1 * c - x2 * s, mask=mask)
    tl.store(y_ptr + start + HALF, x1 * s + x2 * c, mask=mask)


def rope_triton(x, cos, sin, rows=16, warps=4):
    assert x.is_contiguous()
    B, H, N, D = x.shape
    y = torch.empty_like(x)
    rope_kernel[(B * H, triton.cdiv(N, rows))](x, y, cos, sin, N,
                                               HALF=D // 2, ROWS=rows, num_warps=warps)
    return y


if __name__ == "__main__":
    from qwen_model import rope

    for N in [1024, 100]:
        x = torch.randn(2, 14, N, 64, device="cuda")
        position = torch.arange(N, device="cuda")
        cos, sin = rope_tables(position, 64)
        diff = (rope_triton(x, cos, sin) - rope(x, position)).abs().max().item()
        print("N =", N, " max difference:", diff)
