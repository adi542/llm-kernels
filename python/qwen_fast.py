import torch
import torch.nn as nn
from qwen_model import RMSNorm, MLP, Attention, Block, Qwen
from triton_rmsnorm import rmsnorm
from swiglu_triton import swiglu_triton
from rope_triton import rope_triton, rope_tables
from flash_triton import flash_attention_triton


class FastRMSNorm(RMSNorm):
    def forward(self, x):
        flat = x.view(-1, x.shape[-1])
        return rmsnorm(flat, self.weight.data, self.eps).view(x.shape)


class FastMLP(MLP):
    def forward(self, x):
        return self.down_proj(swiglu_triton(self.gate_proj(x), self.up_proj(x)))


class FastAttention(Attention):
    def forward(self, x, cos, sin):
        B, N, _ = x.shape
        q = self.q_proj(x).view(B, N, self.n_heads, self.D).transpose(1, 2).contiguous()
        k = self.k_proj(x).view(B, N, self.n_kv, self.D).transpose(1, 2).contiguous()
        v = self.v_proj(x).view(B, N, self.n_kv, self.D).transpose(1, 2).contiguous()
        q = rope_triton(q, cos, sin)
        k = rope_triton(k, cos, sin)
        out = flash_attention_triton(q, k, v, causal=True)     # GQA without copying K and V
        out = out.transpose(1, 2).reshape(B, N, self.n_heads * self.D)
        return self.o_proj(out)


class FastBlock(Block):
    def __init__(self, dim=896):
        super().__init__(dim)
        self.input_layernorm = FastRMSNorm(dim)
        self.self_attn = FastAttention(dim)
        self.post_attention_layernorm = FastRMSNorm(dim)
        self.mlp = FastMLP(dim)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class FastQwen(Qwen):
    def __init__(self, vocab=151936, dim=896, n_layers=24):
        super().__init__(vocab, dim, n_layers)
        self.layers = nn.ModuleList([FastBlock(dim) for _ in range(n_layers)])
        self.norm = FastRMSNorm(dim)

    def forward(self, ids, position):
        cos, sin = rope_tables(position, 64)
        x = self.embed_tokens(ids)
        for layer in self.layers:
            x = layer(x, cos, sin)
        x = self.norm(x)
        return x @ self.embed_tokens.weight.T


if __name__ == "__main__":
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from qwen_run import generate, NAME

    tok = AutoTokenizer.from_pretrained(NAME)
    hf = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).to("cuda").eval()
    fast = FastQwen().to("cuda").eval()
    fast.load_state_dict(hf.model.state_dict())

    ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda")
    position = torch.arange(ids.shape[1], device="cuda")
    with torch.no_grad():
        mine, ref = fast(ids, position), hf(ids).logits
    print("logits relative difference:", ((mine - ref).abs().max() / ref.abs().max()).item())

    out = generate(fast, ids, 20)
    print(tok.decode(out[0]))
    print("same as Hugging Face:", torch.equal(out, hf.generate(ids, max_new_tokens=20, do_sample=False)))
