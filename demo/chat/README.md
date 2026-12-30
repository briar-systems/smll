# Chat

A conversation with SmolLM2, a Llama-style chat model, run from the weights and tokenizer files its authors publish. The program reads the model's dimensions from `config.json`, so the same executable runs the 135M, 360M and 1.7B sizes, and Qwen2.5 0.5B, whose queries, keys and values have biases.

```sh
./demo/chat/fetch.sh
mach dep pull demo/chat
mach build demo/chat --profile release
mach run demo/chat --profile release -- vulkan
mach run demo/chat --profile release -- vulkan "Why is the sky blue?"
mach run demo/chat --profile release -- vulkan --model 1.7B --compact --pack int4
mach run demo/chat --profile release -- vulkan --model 360M --compact --profile
mach run demo/chat --profile release -- vulkan --top-k 40 "Why is the sky blue?"
mach run demo/chat --profile release -- vulkan --check
```

The first argument is `host` or `vulkan`. With no question the program reads one turn per line from standard input and keeps the conversation until an empty line or the end of input. With a question it answers once and prints the token rate. Answers are sampled at temperature 0.2 from the top 0.9 of the probability mass, the settings the model card of SmolLM2 recommends, and stop at 256 tokens; `--top-k n` additionally restricts each draw to the top `n` tokens.

| Flag | Meaning |
| --- | --- |
| `--model 135M\|360M\|1.7B\|Qwen2.5-0.5B` | Which fetched model to run, SmolLM2 360M by default |
| `--check` | Compare against the values recorded from PyTorch instead of chatting |
| `--profile` | Print GPU kernel and idle breakdowns for one prompt pass and one token |
| `--compact` | Keep the weights in the 16 bits they are published in |
| `--narrow`, `--no-narrow` | With `--compact`, multiply in the 16 bits of the weights or in `single`. Vulkan narrows by default, the CPU and `--check` do not |
| `--pack int8\|int4\|int4-min` | Pack the projections of every block to eight, four, or asymmetric four bits |
| `--top-k n` | Restrict sampling to the top `n` tokens (`0` keeps all, default). Non-zero `n` uses `llama.feed_sample` (or `llama.feed_topk` + `sample.pick_top` under `--profile`), which probe on-device selection and fall back to the host when unsupported; `--top-k` (including `0`) is refused with `--check` |

The published weights are `bfloat`, so `--compact` loses nothing: the logits are the same to the last digit. It halves the model's memory, which the 1.7B size needs on a GPU with 8 GB. On Vulkan it costs no speed. The host widens the weights as it reads them, so it costs little speed there either.

`--narrow` rounds what the weights multiply to `bfloat` as well, so on Vulkan the products run on the matrix units of a device that has them for it. One line sets it, `session.work.autocast = T.Autocast.bfloat{}`, and everything between the products stays in `single`. It needs `--compact` and takes no `--pack`. The 1.7B size on an RTX 2080 SUPER with `--compact`, a question of 470 tokens and 64 tokens after it, on a machine with other work running:

| | Question | Each token after it |
| --- | --- | --- |
| with `--no-narrow` | 403 ms | 31 ms |
| narrowed | 149 ms | 17 ms |

The first question of a run takes 1.5 to 3 s more either way, while the driver builds the shaders. The scores change. Over 4096 positions of text they differ by 0.045 on average from those without `--narrow`, by 0.69 at most, and 4031 positions keep their most likely token. The perplexity of all three sizes over two texts stays within 0.1%, measured with [the evaluation demo](../eval/README.md). On the CPU the added conversions cost more than they save.

`--pack` loads the weights on the host, packs the projections onto the device with `llama.pack` and frees the host copy, so the device never holds them dense. The embedding table and the normalizations stay dense, in 16 bits with `--compact`. Packing rounds the weights, so the answers differ from the dense model's and `--check` refuses it.

SmolLM2 answering one question, on an RTX 2080 SUPER with `--compact` and on 16 threads of a Ryzen 7 5800X3D without it, on a machine with other work running. The rate includes the pass over the question.

| Size | Projections | Weights on the GPU | Load | Tokens a second | Weights on the host | Tokens a second |
| --- | --- | --- | --- | --- | --- | --- |
| 135M | dense | 269 MB | 0.1 s | 68 | 538 MB | 26 |
| | INT8 | 176 MB | 0.6 s | 75 | 232 MB | 33 |
| | INT4 | 123 MB | 0.6 s | 74 | 179 MB | 38 |
| 360M | dense | 723 MB | 0.2 s | 50 | 1447 MB | 10 |
| | INT8 | 448 MB | 1.5 s | 66 | 542 MB | 15 |
| | INT4 | 291 MB | 1.4 s | 69 | 385 MB | 19 |
| 1.7B | dense | 3422 MB | 0.7 s | 18 | | |
| | INT8 | 2013 MB | 8.7 s | 42 | | |
| | INT4 | 1208 MB | 6.9 s | 47 | | |

Dense on an idle machine:

| Size | Download | Tokens a second on an RTX 2080 SUPER | On a Ryzen 7 5800X3D |
| --- | --- | --- | --- |
| 135M | 270 MB | 73 | 37 |
| 360M | 725 MB | 52 | 15 |
| 1.7B | 3.4 GB | 17 with `--compact` | 3.2 |

## What the model needs

The model is `smll.models.llama` in the library, and [the fine-tune demo](../finetune) trains the same module. It is built from:

- Root mean square normalization (`nn.rmsnorm`) before attention and before the perceptron.
- Rotary positions: each pair of query and key features is turned by an angle that grows with the position. `smll.models.rope` gives the angles, stretched for models that ask for it, and `ops.rotate` applies their cosines and sines.
- Grouped attention: the 135M and 360M sizes have a third as many key and value heads as query heads. Queries are viewed as `[shared heads, group, positions, depth]` and broadcast against keys shaped `[shared heads, 1, positions, depth]`, so nothing is repeated.
- A gated perceptron: `down(silu(gate(x)) * up(x))`.
- Projections in PyTorch's `[outputs, inputs]` layout, registered as plain parameters under the published names and filled by `safetensors.load`.
- The output projection is the token embedding table.
- Qwen2.5 adds a bias to the queries, keys and values.

A `llama.Session` caches the rotated keys and the values of every position, so each new token costs one position, and rewinds its tape after every block. The program opens one of 2048 positions, which bounds a conversation. A full one starts over.

## Checking against PyTorch

`--check` runs every conversation of `reference/<size>.json` and fails unless:

- the program's own chat template and tokenizer produce exactly the recorded token ids,
- the ten listed next-token logits agree within 0.01 and the most likely token is the same,
- the 40-token greedy continuation is identical.

With `--narrow` the listed logits have to agree within 0.5 and the most likely token still has to be the same. The continuation is not required to be, because a small difference turns a near tie into another text. The check prints how many of the 40 tokens agree before the first that does not. Across the three sizes on Vulkan the largest logit difference is 0.28, the most likely token is always the same, and 10 of the 15 continuations are identical, all five of the 1.7B size among them.

The conversations cover digits, accented text, a blank line inside a question and a second turn. Without `--narrow` the largest logit difference across the three sizes of SmolLM2 on either device is 0.00005, and that of Qwen2.5-0.5B on Vulkan is 0.00005 too.

`python demo/chat/reference.py [135M|360M|1.7B|Qwen2.5-0.5B]` regenerates a reference from `out/data/<name>`. It needs `torch` and `transformers` and uses no network.

- `fetch.sh [135M|360M|1.7B|Qwen2.5-0.5B]` downloads `config.json`, `model.safetensors`, `vocab.json` and `merges.txt` from `HuggingFaceTB/SmolLM2-<size>-Instruct` or `Qwen/Qwen2.5-0.5B-Instruct` at a pinned revision into `out/data/<name>`, with `tokenizer.json` and `tokenizer_config.json` for `reference.py` alone. It verifies each sha256 and skips a file that is already valid.

## Tokenizer

SmolLM2 uses a byte-level BPE tokenizer like GPT-2's with three differences, all handled by `smll.text.tokenizer`:

- Every digit is a piece of its own (`tokenizer.SMOLLM`).
- The vocabulary lacks 21 of the 256 bytes. A byte without a token is dropped.
- `<|im_start|>` and `<|im_end|>` mark the turns and encode whole (`tokenizer.special`).

Qwen2.5 cuts text by the rules of `tokenizer.QWEN2`. Its `vocab.json` lacks the tokens that mark the turns, which only `tokenizer.json` lists, so `tokenizer.append` adds them.
