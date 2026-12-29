import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from qwen_model import Qwen

NAME = "Qwen/Qwen2.5-0.5B"


def generate(model, ids, steps):
    for _ in range(steps):
        position = torch.arange(ids.shape[1], device=ids.device)
        with torch.no_grad():
            logits = model(ids, position)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=-1)
    return ids


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(NAME)
    hf = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).to("cuda").eval()

    model = Qwen().to("cuda").eval()
    model.load_state_dict(hf.model.state_dict())

    ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda")
    position = torch.arange(ids.shape[1], device="cuda")
    with torch.no_grad():
        mine, ref = model(ids, position), hf(ids).logits
    print("logits relative difference:", ((mine - ref).abs().max() / ref.abs().max()).item())

    out = generate(model, ids, 20)
    print(tok.decode(out[0]))
    print("same as Hugging Face:", torch.equal(out, hf.generate(ids, max_new_tokens=20, do_sample=False)))
