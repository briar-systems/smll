# GPT-2

The pretrained GPT-2 (124M) weights and tokenizer files, what PyTorch and Hugging Face produce from them, and an SMLL program that runs the model and checks itself against those values.

```sh
./demo/gpt2/fetch.sh
mach dep pull demo/gpt2
mach build demo/gpt2 --profile release
mach run demo/gpt2 --profile release -- vulkan
mach run demo/gpt2 --profile release -- vulkan "The meaning of life is"
```

The first argument is `host` or `vulkan`. With no prompt the program runs every prompt of `reference.json` and fails unless the token ids are identical, the listed next-token logits agree within 0.01 and the 30-token greedy continuation is identical. With a prompt it samples 120 tokens from the 40 most likely at temperature 0.8. The program keeps the attention keys and values of every position it has processed, so each new token costs one position.

GPT-2's published projections store their weights as `[inputs, outputs]`, the transpose of a linear layer, so the program declares them itself as plain parameters under the published names instead of using `nn.linear`.

`python demo/gpt2/reference.py` regenerates `reference.json`.

- `fetch.sh` downloads `model.safetensors`, `vocab.json` and `merges.txt` from `openai-community/gpt2` at a pinned revision into `out/data/`, about 550 MB. It verifies each sha256 and skips a file that is already valid.
- `reference.py` reads `out/data/` and writes `reference.json`. It needs `torch`, `transformers` and `safetensors` and uses no network.
- `unicode.py` writes `src/tokenizer/unicode.mach`: the letter, number and whitespace ranges of the pre-tokenizer, and the tables `smll.wordpiece` normalizes and cuts text by. It needs a Python whose `unicodedata` is Unicode 16.0.0, the version `tokenizers` 0.23 classifies with, and `tokenizers` 0.23.3 itself, which it reads the WordPiece tables out of.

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
