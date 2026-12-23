# smll

Version 0.6.0.

| Artifact | Kind | Entry |
| :--- | :--- | :--- |
| `smll` | `static` | `smll.lib.smll` |

| Directory | |
| :--- | :--- |
| [`backend/`](backend/README.md) | typed device interface |
| [`lib/`](lib/README.md) |  |
| [`models/`](models/README.md) |  |
| [`sentencepiece/`](sentencepiece/README.md) | SentencePiece tokenizer (Llama score-based and merge-rank variants) |
| [`tokenizer/`](tokenizer/README.md) | byte-level BPE tokenizer compatible with GPT-2, Llama 3 and SmolLM2 |

| Module | |
| :--- | :--- |
| [`audio`](audio.md) | sound for models that listen: WAV files, resampling, and the log-mel features Whisper models read |
| [`autograd`](autograd.md) | reverse-mode differentiation over a recorded tape, with Hessian-vector products by differentiating backward again |
| [`backend`](backend.md) | typed device interface |
| [`data`](data.md) | datasets as indexed example sources, their views, index batches and differentiable row selection |
| [`gguf`](gguf.md) | fail-closed GGUF v3 reader with positioned tensor reads and strict validation caps |
| [`idx`](idx.md) | IDX files, the big-endian tensor format of MNIST and Fashion-MNIST, read as datasets with positioned reads |
| [`io`](io.md) | versioned little-endian model weights and training checkpoints |
| [`kernel`](kernel.md) | maps tensor layouts onto backend commands |
| [`loader`](loader.md) | shuffled mini-batches assembled by worker threads ahead of one consumer |
| [`nn`](nn.md) | model parameters, layers and differentiable losses |
| [`ops`](ops.md) | eager differentiable operations |
| [`optim`](optim.md) | parameter updates, learning rate schedules and gradient clearing on the model's device |
| [`payload`](payload.md) | streaming payload readers, representability checks, and chunked tensor transfers shared by model loaders |
| [`quant`](quant.md) | symmetric weight-only quantization for inference on a separate or shared device |
| [`safetensors`](safetensors.md) | model parameters in the safetensors format, keyed by parameter name |
| [`sample`](sample.md) | choosing the next token from host-side scores |
| [`sentencepiece`](sentencepiece.md) | SentencePiece tokenizer (Llama score-based and merge-rank variants) |
| [`tensor`](tensor.md) | tensor storage, zero-copy views, host access and operation recording |
| [`tokenizer`](tokenizer.md) | byte-level BPE tokenizer compatible with GPT-2, Llama 3 and SmolLM2 |
| [`transform`](transform.md) | per-example transforms composed into pipelines |
| [`vision`](vision.md) | padding, convolution, transposed convolution and pooling on images shaped [batch, channels, height, width] |
| [`wordpiece`](wordpiece.md) | WordPiece tokenizer compatible with BERT, read from a Hugging Face vocab.txt |

Depends on `std`, `math`, `json`.
