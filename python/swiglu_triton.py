import torch
import triton
import triton.language as tl


@triton.jit
def swiglu_kernel(gate_ptr, up_ptr, h_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(axis=0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    g = tl.load(gate_ptr + i, mask=mask, other=0.0)
    u = tl.load(up_ptr + i, mask=mask, other=0.0)
    silu = g / (1 + tl.exp(-g))
    tl.store(h_ptr + i, silu * u, mask=mask)


def swiglu_triton(gate, up, block=1024):
    assert gate.is_contiguous() and up.is_contiguous()
    h = torch.empty_like(gate)
    n = gate.numel()
    swiglu_kernel[(triton.cdiv(n, block),)](gate, up, h, n, BLOCK=block)
    return h


if __name__ == "__main__":
    for shape in [(2, 50, 4864), (3, 333)]:
        gate = torch.randn(shape, device="cuda")
        up = torch.randn(shape, device="cuda")
        ref = torch.nn.functional.silu(gate) * up
        print(shape, "max difference:", (swiglu_triton(gate, up) - ref).abs().max().item())
