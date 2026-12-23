# Embed

Search by meaning with all-MiniLM-L6-v2, the most downloaded sentence encoder on Hugging Face, from the weights and vocabulary its authors publish. The model turns a passage into 384 numbers so that passages meaning similar things point the same way, and a search is a dot product.

```sh
./demo/embed/fetch.sh
mach dep pull demo/embed
mach build demo/embed --profile release
mach run demo/embed --profile release -- vulkan "how do plants make food" "tallest peak on earth"
mach run demo/embed --profile release -- vulkan --file notes.txt
mach run demo/embed --profile release -- vulkan --check
```

The first argument is `host` or `vulkan`, and every other one is a query. With no query the program reads one a line from standard input. It answers with the five closest passages and their cosine similarity:

```
how do plants make food
  0.554  Photosynthesis lets plants turn sunlight, water and carbon dioxide into sugar and oxygen.
  0.464  The mitochondria release the energy stored in food so a cell can use it.
  0.322  Salt draws moisture out of vegetables, which is why salted cucumbers go limp.
tallest peak on earth
  0.657  Mount Everest is the highest mountain above sea level.
  0.256  Iceland sits on a ridge where two tectonic plates are pulling apart.
```

Neither query shares a content word with its answer. The passages are the 60 lines of [`corpus.txt`](corpus.txt), and `--file` searches the lines of any text file instead.

| Flag | Meaning |
| --- | --- |
| `--file path` | Search this file, one passage per line |
| `--check` | Compare against the values recorded from Hugging Face instead of searching |
| `--ids` | Print the token ids of every passage instead of searching |

## What the model needs

The encoder is `smll.models.bert` in the library and the tokenizer is `smll.text.wordpiece`. Together they are:

- Token, position and segment vectors summed and normalized.
- Six blocks of bidirectional attention and a perceptron, each added to its input and then normalized, with the exact GELU (`ops.gelu_erf`).
- A padding bias (`nn.padding_bias`) so that passages of different lengths share a batch without seeing each other's filler.
- The mean of the hidden states over a passage's own tokens, scaled to unit length (`bert.pool`).
- WordPiece: text is cleaned of control characters, lowercased and stripped of accents, cut at whitespace, punctuation and ideographs, and each word is cut into the longest pieces the vocabulary holds.

## Checking against Hugging Face

`--check` embeds the 14 sentences of `reference.json` as one padded batch and fails unless:

- every sentence gives exactly the recorded token ids,
- the first eight components of every vector agree within 0.0001,
- all 196 pairwise similarities agree within 0.0001.

The sentences cover accents and case, a 35-letter word, Japanese, Chinese, Korean, Greek, Cyrillic, Hebrew and Arabic, emoji and symbols, every kind of whitespace and invisible character, a word too long to cut, a text past the model's 256-token limit and the empty string. The largest difference on either device is 0.0000004.

Beyond that check, the tokenizer was compared with Hugging Face's on 8,408 lines of Shakespeare and random text drawn from 24 Unicode blocks, 93,386 tokens, and gave the same ids on every line. A search over 4,892 lines of Shakespeare returns PyTorch's five passages with PyTorch's scores.

| | SMLL, CPU | PyTorch, CPU | SMLL, Vulkan | PyTorch, CUDA |
| --- | --- | --- | --- | --- |
| 4,892 lines of verse | 14.3 s | 3.6 s | 2.6 s | 0.77 s |

Measured on a Ryzen 7 5800X3D and an RTX 2080 SUPER, in batches of 32. The exact GELU is composed of two dozen elementwise passes here, which is most of the CPU gap.

`python demo/embed/reference.py` regenerates `reference.json` from `out/data`. It needs `torch` and `transformers` and uses no network.

- `fetch.sh` downloads `config.json`, `vocab.txt` and `model.safetensors` (91 MB) from `sentence-transformers/all-MiniLM-L6-v2` at a pinned revision into `out/data`. It verifies each sha256 and skips a file that is already valid.

## Other encoders

`bert.read` takes the dimensions from any BERT-style `config.json` whose activation is `gelu`, and `bert.build` registers a `BertModel`'s parameter names, so other encoders of the family load the same way. Pass `bert.Pooling.first{}` for models that use the classification token, as the BGE models do, and call `wordpiece.keep_case` for a cased vocabulary. Text is taken as plain text: a `[MASK]` written in it is three pieces, not the mask token.
