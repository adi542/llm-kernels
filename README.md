# LLM kernels in CUDA and Triton

The memory-bound kernels used inside transformers, written from scratch in CUDA
on an NVIDIA Tesla T4 and measured in GB/s against the T4's memory bandwidth
(320 GB/s spec, ~250 GB/s achievable in practice). Every version is checked for
correctness against a CPU reference, and the final kernels are callable from PyTorch.

Why GB/s and not GFLOPS: these kernels do only a few operations per number while
reading and writing every number (arithmetic intensity ~0.5 to 3 FLOPs/byte, far below
the T4's ridge point of ~18 to 25). They are limited by memory, not math, so they are
measured against the memory limit.

## 1. Parallel reduction (sum)

N = 16,777,216 floats (64 MB), 256 threads per block. Checked against a CPU sum in
double precision. Average of 20 runs.

| Version | Idea | GB/s | vs v1 |
| --- | --- | --- | --- |
| v1 | Interleaved addressing | ~26 | 1x |
| v2 | Packed active threads (no divergence) | ~34 | 1.3x |
| v3 | Sequential addressing (no bank conflicts) | ~50 | 2x |
| v4 | Thread coarsening: grid-stride loop, 64 elements per thread | ~215 | 8x |
| v5 | + warp shuffles (1 barrier per block instead of 9) | ~221 | 8.5x |

What I learned:
- **Divergence:** v1's active threads are scattered across all 8 warps, so every
  warp runs every step. Packing them (v2) cuts the warp-steps from 47 to 12.
- **Bank conflicts:** v2's packed threads read addresses 2, 4, 8... apart, landing
  on the same shared memory banks. Sequential addressing (v3) makes neighbouring
  threads read neighbouring addresses: conflict-free.
- **Thread coarsening was the real win:** v1 to v3 all run one reduction tree per
  256 elements, so the tree's barriers dominate. Having each thread first sum 64
  elements in a register (v4) means one tree per 16,384 elements: 4x faster than v3,
  at ~89% of the measured memory limit.
- **Warp shuffles** (v5) remove shared memory and barriers from the tree, but since
  the tree was already negligible after coarsening, they only add ~3% here.

## 2. Softmax (row-wise, numerically safe)

4096 rows x 1024 columns, FP32. Checked against a double-precision CPU softmax.
GB/s is effective bandwidth: the minimum traffic (read input once + write output once)
divided by time.

| Version | Idea | GB/s |
| --- | --- | --- |
| v1 | One thread per row, three passes | ~21 |
| v2 | One block per row, shared memory trees for max and sum | ~138 |
| v3 | One block per row, warp-shuffle block reductions | ~176 |
| v4 | Online softmax: max and sum in one pass, then the write pass | ~147 |

What I learned:
- **One block per row** (v2) fixed three problems at once: coalesced reads (neighbouring
  threads read neighbouring elements), enough threads to fill all 40 SMs, and short
  per-thread work instead of a 1024-step chain. 6.6x faster than v1.
- **Warp shuffles mattered much more here than in reduction** (+29% vs +3%): each row is
  short and needs two reductions, so the trees were a large share of the work.
- **Online softmax was slower standalone** on the T4. Rows fit in cache, so the pass it
  saves was cheap, while its update adds two exponentials and a dependency chain per
  element. Its real value is enabling fusion: in Flash Attention the scores are never
  stored, so softmax must be computed in a single streaming pass.
- **Testing lesson:** my first checker reported NaN outputs as "correct" (every
  comparison with NaN is false). It now checks for NaN explicitly.

## 3. RMSNorm and LayerNorm

4096 rows x 1024 columns, FP32, one block per row, warp-shuffle block reductions
(shared in `reduce.cuh`). Checked against double-precision CPU references.

| Kernel | Reductions per row | Passes over each row | GB/s |
| --- | --- | --- | --- |
| RMSNorm (Llama-style) | 1 (sum of squares) | 2 | ~196 |
| LayerNorm (GPT-2-style) | 2 (mean, then variance) | 3 | ~164 |

What I learned:
- **RMSNorm is ~16% faster than LayerNorm** in the same run: one fewer reduction and one
  fewer pass. That cost difference is part of why modern LLMs switched to RMSNorm.
- **LayerNorm's variance uses two passes** (mean first, then squared distances from the
  mean) instead of the one-pass shortcut E[x^2] - mean^2, which loses precision through
  catastrophic cancellation.
- **`rsqrtf`** computes 1/sqrt in one instruction, so each output is a multiplication
  instead of a division.

## 4. Calling the kernels from PyTorch

`python/torch_ext.py` compiles softmax v3 and RMSNorm as a PyTorch extension
(`torch.utils.cpp_extension.load_inline`): a C++ wrapper validates the tensors
(device, dtype, shape, contiguity), allocates the output, and launches the kernel on
the tensors' raw GPU pointers. Outputs match PyTorch to within ~1e-6.

| Kernel | Mine | PyTorch | Notes |
| --- | --- | --- | --- |
| Softmax | ~160 GB/s | `torch.softmax`: ~217 GB/s | |
| RMSNorm | ~185 GB/s | plain PyTorch ops: ~65 GB/s | **2.9x faster: fusion** |
| RMSNorm | ~185 GB/s | `F.rms_norm`: ~234 GB/s | PyTorch's own fused kernel |

What I learned:
- **Kernel fusion:** written as separate PyTorch operations, RMSNorm runs as several
  kernels that each read and write full tensors in memory (~6 trips of 16 MB). One
  fused kernel reads the input once and writes the output once: 2.9x faster.
- **The gap to PyTorch's best kernels** comes from two things mine don't do yet: loading
  each row into registers once (mine reads each row two or three times) and wider
  vectorized memory loads.

## 5. Triton

The same kernels rewritten in Triton (`python/triton_*.py`), FP32 on a T4, raced in the
same run against PyTorch and my CUDA versions.

### Memory-bound kernels (4096 x 1024, FP32)

| Kernel | My Triton | PyTorch | My CUDA |
| --- | --- | --- | --- |
| Softmax (row loaded once) | ~232 GB/s | `torch.softmax` ~216 | ~140 |
| RMSNorm | ~234 GB/s | `F.rms_norm` ~234 | ~173 |
| LayerNorm | ~228 GB/s | `F.layer_norm` ~170 | ~164 |
| Fused residual add + RMSNorm | 0.287 ms | add + `F.rms_norm`: 0.352 ms | - |

### Matmul (4096 x 4096, FP32)

| Version | GFLOPS | vs cuBLAS (same run) |
| --- | --- | --- |
| 64 x 64 tiles | ~2,900 | 73% |
| 128 x 128 x 32 tiles, 8 warps (hand-picked) | ~4,100 | ~100% |
| Autotuned over 6 configs | ~4,130 | 94% |
| Autotuned + grouped ordering (GROUP_M = 8) | ~4,560 | 110% |

Across runs, the final version lands at roughly 94-110% of cuBLAS: the T4's clock varies
with temperature, so only same-run comparisons are meaningful.

### torch.compile

RMSNorm: plain PyTorch ~64 GB/s, `torch.compile` ~224, my Triton ~235. The generated
kernel (`triton_per_fused_add_mean_mul_pow_rsqrt_0`) fuses all five operations into one
persistent-reduction kernel that loads each row once: the same design as mine.

What I learned:
- **Loading each row once** is what separates the fastest kernels: my CUDA versions read
  each row 2-3 times, my Triton versions and PyTorch's best kernels read it once.
- **Padding must stay harmless after every step:** in LayerNorm, padded zeros become
  -mean after centering, so they are zeroed with `tl.where`. Tested on 1000-column rows.
- **Fusion can be predicted by counting memory trips:** add + RMSNorm goes from 5 trips
  to 4, predicting a 20-25% gain; measured 22%.
- **Matmul tile choice spans 2.3x:** the best is 128 x 128 tiles with 64 outputs per
  thread, the same configuration as my CUDA kernels 4-5. Autotuning finds it
  automatically; grouped ordering adds 12% from L2 cache reuse alone.
- **`torch.compile` gets within ~5% for fusable patterns.** Hand-written kernels matter
  when the algorithm must change (Flash Attention), for the last few percent, or for
  unusual data formats.
- **Tooling limit:** Triton dropped Turing (sm_75) support after version 3.2. FP16
  `tl.dot` on the T4 is correct but runs at 0.1 TFLOPS (no tensor cores), while cuBLAS
  FP16 reaches 24 TFLOPS. FP16 Triton benchmarks need an Ampere or newer GPU.

## 6. Flash Attention (FlashAttention-2 forward pass, Triton)

Written from the algorithm up: first in plain PyTorch with explicit tile loops
(`flash_torch.py`), then as a Triton kernel (`flash_triton.py`). One program per tile
of queries walks through all tiles of K and V, keeping a running max `m`, running sum
`l` and un-normalized output `acc` in registers, rescaling both by
`alpha = exp(m_old - m_new)` whenever the max grows (online softmax, extended to the
output), and dividing by `l` once at the end. The N x N score matrix only ever exists
as one small tile, on-chip. Supports causal masking (the loop stops at the end of the
query tile), batch and heads (2D grid), and any sequence length (masks at the edges).

**Correctness:** matches naive attention and PyTorch's `scaled_dot_product_attention`
to ~5e-7 (FP32), causal and non-causal, N = 1024 and 1000, shape (2, 12, 1024, 64).

### Benchmark (B = 1, H = 12, d = 64, causal, FP32, T4)

| N | Naive | PyTorch SDPA | Mine | Mine vs naive | Mine vs SDPA |
| --- | --- | --- | --- | --- | --- |
| 1,024 | 3.33 ms, 105 MB | 0.96 ms, 3 MB | 1.04 ms, 3 MB | 3.2x faster | 92% of its speed |
| 2,048 | 10.51 ms, 413 MB | 2.39 ms, 6 MB | 3.78 ms, 6 MB | 2.8x | 63% |
| 4,096 | 41.38 ms, 1,640 MB | 8.96 ms, 13 MB | 14.20 ms, 13 MB | 2.9x | 63% |

Memory matches PyTorch's fused kernel exactly (only the output), 126x less than naive
at N = 4,096. Time still grows ~4x per doubling of N: Flash Attention removes the
N x N **memory**, not the N x N **math**.

### Three optimizations, measured

| Optimization | Effect on T4 FP32 | Why |
| --- | --- | --- |
| Split the causal loop (mask only the diagonal tile) | 3-9% slower | masking was cheap next to the matmuls, and two loops pipeline worse |
| `exp2` with log2(e) folded into the scale | no change | saves one multiply per score, against ~128 FMAs |
| Autotuning (best: 64 x 64 tiles, 4 warps, 1 stage) | **1.3-1.6x faster** | changes how the matmuls run, and in FP32 they are almost all the work |

Lesson: optimize what dominates. On tensor cores (FP16), where the matmuls are ~8x
faster, the first two should start to matter, which is why FlashAttention-2 uses them.

### Inside GPT-2

Plugged into my GPT-2 (OpenAI weights) in place of `scaled_dot_product_attention`:
- logits match Hugging Face's GPT-2 to 7.6e-5, like PyTorch's attention
- generated text is **identical to PyTorch's, token for token**, over 30 steps
  (sequence lengths 9 to 38, so every padding and masking path is exercised)
- end to end, 8 x 1,024 tokens: SDPA ~565 ms, mine ~620 ms, naive ~775 ms.
  Attention is ~12% of GPT-2's time, so differences in the kernel shrink end to end
- peak memory is the same for all three at N = 1,024: the 1.65 GB of logits sets the
  peak, above naive attention's ~1.2 GB per layer

Benchmarking lessons: warm up before measuring memory (the autotuner allocates a
~256 MB buffer), and run `gc.collect()` before measuring (autotuning left ~2 GB of
garbage in a reference cycle, which first looked like my kernel's memory).

## 7. Qwen2.5-0.5B on my own kernels

Qwen2.5-0.5B written from scratch (RMSNorm, RoPE, grouped-query attention, SwiGLU),
running with the official weights. In FP32 its logits match Hugging Face to about 4e-6
(relative), and greedy text is identical, token for token.

### Two new fused kernels (Triton, FP32, T4)

| Kernel | Input | PyTorch | Mine | Speedup | Predicted |
| --- | --- | --- | --- | --- | --- |
| RoPE | 8 x 14 x 1024 x 64 | 1.183 ms | **0.253 ms** | 4.7x | 4.5x |
| SwiGLU | 8 x 1024 x 4864 | 3.274 ms | **1.942 ms** | 1.69x | 1.67x |

The predictions come from counting memory traffic. For RoPE, PyTorch runs 7 separate
operations and moves 18 S (S = half of x). Fused, it reads x once and writes the result
once: 4 S. The math is the same, only the trips to memory go away.

My first RoPE kernel gave each program one token and reached only 125 GB/s. Giving each
program 16 tokens took it to 232 GB/s, close to the T4's practical limit.

### Inside the full model (1 x 2048 tokens, FP32, T4, median of 5 rounds)

| Version | Time |
| --- | --- |
| Plain PyTorch | 760 ms |
| All four of my kernels | 751 ms |
| My RMSNorm, RoPE, SwiGLU + PyTorch's attention | 728 ms |
| Same, computing logits for the last token only | **574 ms** |

Where the time goes (one profiled run of each):

| | Plain PyTorch | My kernels |
| --- | --- | --- |
| Matmuls | 611 ms | 582 ms (same work, run-to-run noise) |
| Attention | 111 ms | 196 ms |
| Everything else | 49 ms | 24 ms |

**Why four fast kernels hardly change the total:** matmuls take 75-80% of the time and are
the same in both versions. Everything my small kernels can speed up is only about 6%.

**Why my Flash Attention lost here:** it is 1.8x slower than PyTorch's FP32 kernel on this
GPU, and attention grows with N^2, so the gap grows with longer inputs. The model
therefore uses PyTorch's attention by default. FP16 on a newer GPU is still to be tested.

**The biggest win was removing work:** the model computed scores for the next word at all
2048 positions, but generation uses only the last one. That single matmul is about 28% of
all matmul work. Skipping the unused rows saved 154 ms, more than all my kernels together.

### Greedy text can change with precision

In bfloat16, Hugging Face's own greedy output changes when its KV-cache is turned on or
off. After "The capital of France is Paris.", the top two words are 0.125 apart, which is
one bfloat16 step at that size, so a tiny rounding change picks a different word. I compare
models in FP32 for this reason.

## Build and run

    make
    ./bin/reduction
    ./bin/softmax
    ./bin/norms
    python python/torch_ext.py
    python python/triton_softmax.py     # and the other python/triton_*.py files
    python python/compile_demo.py
    python python/flash_triton.py      # correctness
    python python/flash_bench.py       # vs naive and SDPA
    python python/gpt2_flash.py        # inside GPT-2
    python python/rope_triton.py       # fused RoPE
    python python/swiglu_triton.py     # fused SwiGLU
    python python/qwen_fast.py         # Qwen2.5-0.5B on my kernels

Requires the CUDA toolkit, PyTorch with CUDA, and an NVIDIA GPU. Set `-arch` in the
Makefile for your GPU (`sm_75` for a T4).
