# LLM kernels log
Reduction v1 (interleaved, divergent): N=16M, 2.50 ms, 26.9 GB/s (8% of 320). Overhead-bound: modulo + divergence + barriers.
Reduction v2 (strided index): fixes divergence, adds bank conflicts. v3 (sequential addressing): fixes both. Same run: v1 25.6, v2 39.1, v3 51.1 GB/s.
Reduction v4 (grid-stride, 64 numbers/thread, 1024 blocks): 221.6 GB/s (69% of 320, ~89% of vector add). 4x v3. Thread coarsening was the big win.
Reduction v5 (warp shuffles, 1 barrier/block): 221.1 GB/s, ~3% over v4. Tree was already negligible after coarsening.
Softmax v1 (one thread per row, 3 passes): 4096x1024, 1.72 ms, 19.5 GB/s effective (6% of 320). Uncoalesced, too few threads, reads input 3x.
Softmax v2 (one block per row, shared memory trees): 0.256 ms, 131.0 GB/s (41%). 6.7x v1: coalesced, all SMs busy.
Softmax v3 (warp shuffles, 4 barriers/row instead of ~18): 0.195 ms, 172.0 GB/s (54%). +29% over v2: trees matter with short rows.
Softmax v4 (online softmax, 2 passes): 146.7 GB/s vs v3 175.7 in the same run. Slower standalone: rows fit in cache so the saved pass was cheap, and the update adds 2 exps + a dependency chain per element. Its value is enabling fusion (Flash Attention). Also fixed the checker: NaN used to pass as 'correct'.
RMSNorm (one block per row, 1 block reduction, rsqrtf): 4096x1024, 0.172 ms, 194.6 GB/s (61%). Faster than softmax v3: 1 reduction, no exps.
LayerNorm (one block per row, 2 reductions: mean then variance, 3 passes): 0.204 ms, 164.4 GB/s (51%). ~16% slower than RMSNorm (195.8 GB/s, same run): extra reduction + extra pass.
PyTorch extension (load_inline): softmax v3 160 GB/s vs torch.softmax 217. RMSNorm 185 GB/s vs plain PyTorch 65 (2.9x, fusion) vs F.rms_norm 234. Gap to PyTorch's fused kernels: they read each row once (registers) + wider loads.
Triton vector add: 244.7 GB/s vs torch 245.2 (same run), CUDA ~248 earlier. ~10 lines of Python reach the memory limit.
Triton fused softmax (one program per row, row loaded once): 232.2 GB/s vs torch 215.6 vs CUDA v3 139.7 (same run). ~93% of practical limit.
Triton RMSNorm (row loaded once): 233.7 GB/s = F.rms_norm 233.6, CUDA 173.1 (same run). Among fused kernels, reading the row once is the difference.
Triton LayerNorm (row loaded once, tl.where for padded positions): 228.4 GB/s vs F.layer_norm 170.3 (same run). Correct on 1024 and 1000 columns.
Fused add + RMSNorm (Triton, stores h and y): 0.287 ms vs 0.351 for add + RMSNorm separately (same run). 1.22x faster, matches the 5->4 memory-trip prediction. 234 GB/s effective.
Triton matmul FP32 4096: correct (identical to cuBLAS, 1e-6 rel vs double). Tile sweep: 32x32 1786 -> 128x128x32 8 warps 4103 GFLOPS vs cuBLAS 3976 (same run). Best = 64 outputs/thread, same as CUDA kernel 4/5.
Triton matmul autotuned (6 configs, key M,N,K): picked 128x128x32, 8 warps, 2 stages (2 x 32 KB = T4's 64 KB smem). 4128 vs cuBLAS 4388 GFLOPS = 94% (same run). Across runs: 94-103%.
Triton matmul grouped ordering (GROUP_M=8, 1D grid): 4559 vs plain 4070 vs cuBLAS 4154 GFLOPS (same run). +12% from program order alone (L2 reuse). Autotuner chose num_stages=3 this time.
FP16 Triton matmul on T4: correct (rel err 6e-4) but 0.1 TFLOPS. Triton dropped Turing (sm_75) support after 3.2, so no tensor-core codegen. cuBLAS FP16: 24 TFLOPS (6.9x its FP32). Plan: FP16 Triton benchmarks on a rented Ampere+ GPU.
torch.compile RMSNorm: 224 GB/s vs plain 63.7 vs my Triton 234.7 (same run). Generated kernel: triton_per_fused_add_mean_mul_pow_rsqrt_0, one persistent-reduction kernel, row loaded once: same design as mine. Shapes baked in, masks removed, evict_last on weights.
GPT-2 124M forward, 8x1024 tokens, FP32 on T4: 528 ms GPU. Matmuls 83% (volta_sgemm), attention 12% (fmha mem-efficient), GELU+adds+LayerNorm ~4%. LayerNorm only 1%: swapping my kernel would save ~0.3% (Amdahl).
GPT-2 FP16 vs FP32 (8x1024, T4): 148 vs 577 ms, 55,310 vs 14,197 tokens/s = 3.9x (Amdahl predicted ~4.7x). Logits rel err 0.004, same top-1 token 95.3% (random-token input).
Attention baseline (B=1, H=12, d=64, FP32, T4): naive memory grows x4 per doubling of N (1640 MB at N=4096: two 805 MB NxN matrices), fused SDPA grows x2 (13 MB = just the output). Fused 4.6x faster at 4096, but both times still grow ~x4: the math stays quadratic.
Flash Attention in plain PyTorch (one head, tiles 64x64): matches naive attention with and without causal mask (~2e-7). Causal skips fully-masked K tiles: 136 of 256 tiles at N=1024. Safe from NaN because every row sees key 0 in the first tile.
Flash Attention Triton kernel (FP32, one head, no mask, BLOCK_Q=64, BLOCK_K=32): matches naive attention (~4e-7), N=1024 and N=1000.
Flash Attention Triton: causal masking added (CAUSAL constexpr, loop ends at the Q tile's end, tl.where inside diagonal tiles). Correct for causal/non-causal, N=1024 and N=1000 (~4e-7).
Flash Attention Triton: batch + heads via 2D grid (Q tile, B*H pair), pointers offset by bh*N*D. Matches SDPA for (2,12,1024,64), causal and not (~5e-7). Bug caught: forgot to offset o_ptr, all pairs stored into pair 0.
Flash Attention benchmark (B=1, H=12, d=64, causal, FP32, T4): memory = fused SDPA exactly (13 MB at N=4096 vs naive 1640 MB). Time: 2.2x faster than naive at 4096, 46% of SDPA's speed. Untuned: next autotune, split causal loop, exp2.
Flash Attention opt 1 (split causal loop: unmasked part + diagonal): correct, but 3-9% SLOWER on T4 FP32. Masking was cheap vs FP32 dots; two loops pipeline worse (diagonal loop only 2 iterations). Re-test on tensor cores (FP16).
Flash Attention opt 2 (exp2, log2(e) folded into scale): correct, no measurable change on T4 FP32 (saves 1 multiply per score vs ~128 FMAs). Run-to-run noise ~10%.
Flash Attention opt 3 (autotune, 6 configs): best 64x64, 4 warps, 1 stage. 1.3-1.6x faster: N=4096 14.2 ms (63% of SDPA), N=1024 1.04 ms (92%). Bench fix: warm up before measuring memory (autotuner's ~256 MB L2-flush buffer polluted the peak).
GPT-2 with my Flash Attention (FP32, T4): logits match HF (7.6e-5, same as naive/SDPA); generated text identical to SDPA's, token for token. End-to-end 8x1024: SDPA 553 ms, mine 612 ms (-10%), naive 750 ms. Peak memory for mine/naive reads 4130 MB vs SDPA 2181: suspicious (kernel alone = 13 MB), investigate.
Flash Attention: GQA support (Q/O offset by query head, K/V by kv_bh = b*HKV + hq//GROUP). Matches SDPA with repeat_interleave'd K/V for 8:2 heads (~2e-7), no copies made.
RoPE in PyTorch (Llama pairing: i with i+D/2, theta_i = 10000^(-2i/D)): same score for any positions 1 apart (-12.4055 at 1/0, 5/4, 101/100, 1000/999), score changes with distance, length preserved.
SwiGLU MLP in PyTorch (gate/up/down, no bias): matches the hand-worked example; Qwen2.5-0.5B sizes (896 -> 4864), 13M params per MLP.
Qwen2.5-0.5B bridge: RMSNorm (2.4e-7) and RoPE for (B,H,N,D), theta 1e6 (3.7e-6) match Hugging Face in FP32.
Qwen2.5-0.5B architecture complete (494,032,768 params). Against Hugging Face in FP32: attention 1.0e-5, MLP 0.0, full block 5.1e-7 relative.
Qwen2.5-0.5B with real weights in my own code (FP32): logits match HF to 1.6e-6 relative, greedy text identical (25/25 ids). Found: in bf16, HF's own greedy text changes with the KV-cache on or off, because the top 2 scores are one bf16 step (0.125) apart. Compare in FP32.
Fused RoPE kernel in Triton (FP32, T4, 8x14x1024x64): 0.253 ms vs 1.183 ms PyTorch = 4.7x, 232 GB/s. Traffic count predicted 4.5x (18S vs 4S). 1 token per program reached only 125 GB/s (4 warps) or 184 (2 warps); 16 tokens per program fixed it.
Fused SwiGLU kernel in Triton (FP32, T4, 8x1024x4864): 1.942 ms vs 3.274 ms PyTorch = 1.69x, 246 GB/s. Traffic count predicted 1.67x (5S vs 3S).
Fused SwiGLU kernel in Triton (FP32, T4, 8x1024x4864): 1.942 ms vs 3.274 ms PyTorch = 1.69x, 246 GB/s. Traffic count predicted 1.67x (5S vs 3S).
Qwen2.5-0.5B running on my own Triton kernels (RMSNorm, RoPE, SwiGLU, Flash Attention with GQA), FP32 on T4: logits match HF to 3.9e-6 relative, greedy text identical (25/25 ids).
Qwen2.5-0.5B, 1x2048 tokens, FP32, T4, median of 5 rounds: normal 760 ms, all my kernels 751, mine + SDPA 728, + last-token logits only 574 (25% faster). Profile: matmuls ~75-80%; norms+RoPE+SwiGLU+rest 49 -> 24 ms; my Flash Attention 196 ms vs SDPA 111. Skipping unused logits saved more than all kernels.
