# a tiny Llama-style model from Hugging Face with its weights and the logits PyTorch computes, then the same model
# under low-rank adapters from PEFT on every projection, for the tests in src/models/llama.mach
#
# usage: python fixture/torch/llama.py
import pathlib

import torch
from safetensors.torch import save_file
from peft import LoraConfig, get_peft_model
from peft.utils import get_peft_model_state_dict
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

# adapters as PEFT saves them, with both matrices random so a wrong scale or a swapped pair shows
RANK, ALPHA = 3, 7
adapted = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, target_modules=[
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])).eval()
with torch.no_grad():
    for name, p in adapted.named_parameters():
        if "lora_" in name:
            p.normal_(0.0, 0.3)
    logits = adapted(ids).logits

pairs = {k: v.contiguous() for k, v in get_peft_model_state_dict(adapted).items()}
save_file(pairs, str(HERE / "llama_lora.safetensors"))
save_file({"logits": logits.contiguous()}, str(HERE / "llama_lora_expect.safetensors"))
print(sorted((k, tuple(v.shape)) for k, v in pairs.items())[:4], len(pairs), logits.abs().max().item())
