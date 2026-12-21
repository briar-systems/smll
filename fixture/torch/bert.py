# a tiny BERT encoder from Hugging Face with its weights, the hidden states PyTorch computes for a padded batch
# with two segments, and the sentence vectors pooled from them, for the tests in src/models/bert.mach
#
# usage: python fixture/torch/bert.py
import pathlib

import torch
from safetensors.torch import save_file
from transformers import BertConfig, BertModel

HERE = pathlib.Path(__file__).resolve().parent
VOCABULARY, BATCH, LENGTH, SHORT, SECOND = 29, 2, 7, 4, 4

torch.manual_seed(13)
config = BertConfig(vocab_size=VOCABULARY, hidden_size=24, num_hidden_layers=2, num_attention_heads=4,
                    intermediate_size=40, max_position_embeddings=16, type_vocab_size=2, layer_norm_eps=1e-12,
                    hidden_act="gelu", hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
model = BertModel(config, add_pooling_layer=False).eval()

# the default initialization is small enough to hide a wrong layout under the tolerance
with torch.no_grad():
    for name, p in model.named_parameters():
        if "LayerNorm" in name:
            p.uniform_(0.5, 1.5)
        else:
            p.normal_(0.0, 0.4)

# the batch the test builds: ids (5 i + 3) mod vocabulary row-major, the second sequence padded with zeros after
# SHORT tokens, and the first one's tokens from SECOND on in segment one
ids = torch.tensor([(5 * i + 3) % VOCABULARY for i in range(BATCH * LENGTH)]).reshape(BATCH, LENGTH)
mask = torch.ones(BATCH, LENGTH, dtype=torch.long)
ids[1, SHORT:] = 0
mask[1, SHORT:] = 0
segments = torch.zeros(BATCH, LENGTH, dtype=torch.long)
segments[0, SECOND:] = 1

with torch.no_grad():
    hidden = model(input_ids=ids, attention_mask=mask, token_type_ids=segments).last_hidden_state

weights = mask.unsqueeze(-1).to(hidden.dtype)
mean = torch.nn.functional.normalize((hidden * weights).sum(1) / weights.sum(1), dim=-1)
first = torch.nn.functional.normalize(hidden[:, 0], dim=-1)

state = {k: v.contiguous() for k, v in model.state_dict().items() if "position_ids" not in k}
save_file(state, str(HERE / "bert.safetensors"))
save_file({"hidden": hidden.contiguous(), "mean": mean.contiguous(), "first": first.contiguous()},
          str(HERE / "bert_expect.safetensors"))
print(len(state), sorted((k, tuple(v.shape)) for k, v in state.items())[:8], hidden.abs().max().item(), hidden.std().item())
