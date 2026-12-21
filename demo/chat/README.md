# Chat

A conversation with SmolLM2, a Llama-style chat model, run from the weights and tokenizer files its authors publish. The program reads the model's dimensions from `config.json`, so the same executable runs the 135M, 360M and 1.7B sizes.

```sh
./demo/chat/fetch.sh
mach dep pull demo/chat
mach build demo/chat --profile release
mach run demo/chat --profile release -- vulkan
mach run demo/chat --profile release -- vulkan "Why is the sky blue?"
mach run demo/chat --profile release -- vulkan --check
```

The first argument is `host` or `vulkan`. With no question the program reads one turn per line from standard input and keeps the conversation until an empty line or the end of input. With a question it answers once and prints the token rate. Answers are sampled at temperature 0.2 from the top 0.9 of the probability mass, the settings the model card recommends, and stop at 256 tokens.

| Flag | Meaning |
| --- | --- |
| `--model 135M\|360M\|1.7B` | Which fetched size to run, 360M by default |
| `--check` | Compare against the values recorded from PyTorch instead of chatting |
| `--compact` | Keep the weights in the 16 bits they are published in |

The published weights are `bfloat`, so `--compact` loses nothing: the logits are the same to the last digit. It halves the model's memory, which the 1.7B size needs on a GPU with 8 GB. On Vulkan it costs no speed. On the host it is several times slower, because CPU products on 16-bit storage are not optimized.

| Size | Download | Tokens a second on an RTX 2080 SUPER | On a Ryzen 7 5800X3D |
| --- | --- | --- | --- |
| 135M | 270 MB | 73 | 37 |
| 360M | 725 MB | 52 | 15 |
| 1.7B | 3.4 GB | 17 with `--compact` | 3.2 |

## What the model needs

The model is `smll.models.llama` in the library, and [the fine-tune demo](../finetune) trains the same module. It is built from:

- Root mean square normalization (`nn.rmsnorm`) before attention and before the perceptron.
- Rotary positions: each pair of query and key features is turned by an angle that grows with the position. The module computes the cosine and sine tables on the host and applies them with `ops.mul`, `ops.concat` and `ops.add`.
- Grouped attention: the 135M and 360M sizes have a third as many key and value heads as query heads. Queries are viewed as `[shared heads, group, positions, depth]` and broadcast against keys shaped `[shared heads, 1, positions, depth]`, so nothing is repeated.
- A gated perceptron: `down(silu(gate(x)) * up(x))`.
- Bias-free projections in PyTorch's `[outputs, inputs]` layout, registered as plain parameters under the published names and filled by `safetensors.load`.
- The output projection is the token embedding table.

A `llama.Session` caches the rotated keys and the values of every position, so each new token costs one position, and rewinds its tape after every block. The program opens one of 2048 positions, which bounds a conversation. A full one starts over.

## Checking against PyTorch

`--check` runs every conversation of `reference/<size>.json` and fails unless:

- the program's own chat template and tokenizer produce exactly the recorded token ids,
- the ten listed next-token logits agree within 0.01 and the most likely token is the same,
- the 40-token greedy continuation is identical.

The conversations cover digits, accented text, a blank line inside a question and a second turn. The largest logit difference across all three sizes on either device is 0.00005.

`python demo/chat/reference.py [135M|360M|1.7B]` regenerates a reference from `out/data/<size>`. It needs `torch` and `transformers` and uses no network.

- `fetch.sh [135M|360M|1.7B]` downloads `config.json`, `model.safetensors`, `vocab.json` and `merges.txt` from `HuggingFaceTB/SmolLM2-<size>-Instruct` at a pinned revision into `out/data/<size>`, with `tokenizer.json` and `tokenizer_config.json` for `reference.py` alone. It verifies each sha256 and skips a file that is already valid.

## Tokenizer

SmolLM2 uses a byte-level BPE tokenizer like GPT-2's with three differences, all handled by `smll.tokenizer`:

- Every digit is a piece of its own (`tokenizer.isolate_digits`).
- The vocabulary lacks 21 of the 256 bytes. A byte without a token is dropped.
- `<|im_start|>` and `<|im_end|>` mark the turns and encode whole (`tokenizer.special`).
