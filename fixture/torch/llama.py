# a tiny Llama-style model from Hugging Face with its weights and the logits PyTorch computes, for the test in
# src/models/llama.mach
#
# usage: python fixture/torch/llama.py
import pathlib

import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

HERE = pathlib.Path(__file__).resolve().parent
VOCABULARY, BATCH, LENGTH = 23, 2, 7

torch.manual_seed(11)
config = LlamaConfig(vocab_size=VOCABULARY, hidden_size=24, num_hidden_layers=2, num_attention_heads=6,
                     num_key_value_heads=2, intermediate_size=40, rms_norm_eps=1e-5, rope_theta=5000.0,
                     max_position_embeddings=64, tie_word_embeddings=True, attention_bias=False, mlp_bias=False)
model = LlamaForCausalLM(config).eval()

# the default initialization is small enough to hide a wrong layout under the tolerance
with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm" in name:
            p.uniform_(0.5, 1.5)
        else:
            p.normal_(0.0, 0.4)

# the ids the test builds: (5 i + 3) mod vocabulary, row-major over the batch
ids = torch.tensor([(5 * i + 3) % VOCABULARY for i in range(BATCH * LENGTH)]).reshape(BATCH, LENGTH)
with torch.no_grad():
    logits = model(ids).logits

weights = {k: v.contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
save_file(weights, str(HERE / "llama.safetensors"))
save_file({"logits": logits.contiguous()}, str(HERE / "llama_expect.safetensors"))
print(sorted((k, tuple(v.shape)) for k, v in weights.items())[:6], logits.abs().max().item(), logits.std().item())
