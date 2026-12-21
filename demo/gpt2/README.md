# GPT-2 reference assets

The pretrained GPT-2 (124M) weights and tokenizer files, and what PyTorch and Hugging Face produce from them. SMLL is checked against these.

```sh
./demo/gpt2/fetch.sh
python demo/gpt2/reference.py
```

- `fetch.sh` downloads `model.safetensors`, `vocab.json` and `merges.txt` from `openai-community/gpt2` at a pinned revision into `data/`, about 550 MB. It verifies each sha256 and skips a file that is already valid.
- `reference.py` reads `data/` and writes `reference.json`. It needs `torch`, `transformers` and `safetensors` and uses no network.
- `unicode.py` writes `src/tokenizer/unicode.mach`, the letter, number and whitespace ranges of the pre-tokenizer. It needs a Python whose `unicodedata` is Unicode 16.0.0, the version `tokenizers` 0.23 classifies with.

## reference.json

| Key | Content |
| --- | --- |
| `source` | Repository, revision and library versions |
| `config` | Model dimensions, layer norm epsilon and activation |
| `special_tokens` | Tokens that encode whole wherever text spells them |
| `tokenization` | Texts with their exact token ids |
| `prompts` | Prompts with their ids, the top 10 `[id, logit]` pairs at the final position, the sum and maximum of all final logits and a greedy continuation of 30 tokens |
| `tensors` | Name, dtype and shape of every tensor in `model.safetensors` |

Logits are float32 on the CPU in eval mode. `logit_sum` adds them in float64.

## Weights

The file holds 160 float32 tensors named without a `transformer.` prefix, such as `h.0.attn.c_attn.weight`.

- Every `c_attn`, `c_proj` and `c_fc` weight is shaped `[inputs, outputs]`.
- `h.N.attn.bias` is the causal mask, not a learned bias. A model may ignore it.
- There is no output projection tensor. The logits reuse `wte.weight`.
