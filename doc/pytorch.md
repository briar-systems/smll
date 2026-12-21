# Coming from PyTorch

[SMLL](../README.md) · [API reference](smll/README.md)

A tape plays the part of PyTorch's implicit graph. It owns every intermediate value of one forward and backward pass, and `T.reset` releases them all at once.

| PyTorch | SMLL |
| --- | --- |
| `torch.tensor(values)` | `T.from(?t, dims, rank, values, count, tracked)` |
| `a @ b`, `a + b`, `torch.relu(a)` | `ops.matmul(?t, a, b)`, `ops.add(?t, a, b)`, `ops.relu(?t, a)` |
| `x.transpose`, `x.view`, `x[a:b]` | `T.transpose`, `T.reshape`, `T.slice`, all views without a copy |
| `torch.cat`, `torch.stack`, `x[index]` | `ops.concat`, `ops.stack`, `ops.index_select` |
| `nn.Linear(i, o)` and `layer(x)` | `nn.linear(?m, "name", i, o, 1)` and `nn.forward(?t, layer, x)` |
| `nn.Conv2d`, `nn.MaxPool2d`, `nn.Flatten` | `nn.conv2d` with `nn.convolve`, `vision.max_pool2d`, `vision.flatten` |
| `nn.Linear(bias=False)`, `nn.Conv2d(bias=False)` | the last argument of `nn.linear` and of every convolution, zero for no bias |
| `nn.Conv1d` | `nn.conv1d` with `nn.convolve1d` |
| `nn.Conv2d(groups=, dilation=)` | `nn.grouped_conv2d`, with `gap_y` and `gap_x` of the `vision.Placement` one less than the dilation |
| `nn.ConvTranspose2d` | `nn.conv_transpose2d` with `nn.convolve_transposed` |
| `nn.MaxPool2d(padding=)`, `nn.AvgPool2d(padding=)` | `vision.Window{padding: ...}` |
| `nn.Embedding` | `nn.embedding` with `nn.lookup` |
| `nn.LayerNorm`, `nn.BatchNorm1d`, `nn.BatchNorm2d` | `nn.layernorm` with `nn.standardize`, `nn.batch_norm` with `nn.normalize` |
| `torchvision.models.resnet18()` | `resnet.build(?model, resnet.resnet18(classes))` with `resnet.logits` |
| `nn.RMSNorm`, `F.silu` | `nn.rmsnorm` with `nn.rescale`, `ops.silu` |
| `nn.GroupNorm`, `nn.InstanceNorm2d` | `nn.groupnorm` with `nn.group_normalize`, one group per channel for instance normalization |
| `F.leaky_relu`, `F.elu`, `F.softplus` | `ops.leaky_relu`, `ops.elu`, `ops.softplus` |
| `F.interpolate(scale_factor=, mode="nearest")`, `nn.Upsample` | `vision.upsample2d` |
| `F.gelu(x)`, `F.gelu(x, approximate="tanh")`, `torch.erf` | `ops.gelu_erf`, `ops.gelu`, `ops.erf` |
| `attention_mask` of a padded batch | `nn.padding_bias` with `nn.biased_attention` |
| `transformers.BertModel`, sentence-transformers pooling | `bert.build` with `bert.encode`, `bert.pool`, `bert.embed` |
| `p.requires_grad_(False)` | `nn.freeze(p)`, `nn.freeze_all(?model)`, and `nn.thaw` to undo |
| `peft.LoraConfig`, `get_peft_model` | `nn.lora` with `nn.adapt` for one projection, `llama.adapt` for a language model |
| `nn.LSTM`, `nn.GRU` | `nn.lstm`, `nn.gru` with `nn.unroll` |
| `nn.MultiheadAttention`, `nn.TransformerEncoderLayer` | `nn.multihead` with `nn.attend`, `nn.encoder` with `nn.encode` |
| `F.cross_entropy(logits, targets)` | `nn.cross_entropy(?t, logits, labels, count)` for host labels or `nn.nll(?t, nn.log_softmax(?t, logits), targets)` for tensor labels |
| `F.cross_entropy(..., ignore_index=...)` | `nn.cross_entropy_ignore(?t, logits, labels, count, ignore)` with an unsigned label sentinel |
| Optimizer parameter groups | `optim.assign(?o, parameter, group)` |
| `loss.backward()` | `autograd.backward(?t, loss)` |
| `torch.optim.AdamW(...)`, `opt.step()` | `optim.init(?opt, ?model, optim.adamw(0.01), rate)`, `optim.step(?opt)` |
| `clip_grad_norm_(params, 1.0)` | `opt.clip = optim.Clip.norm{1.0}` |
| Learning rate schedulers | `opt.warmup` and `opt.schedule` |
| `model.eval()` with `torch.no_grad()` | a tape from `T.init(?t, 0)` |
| `.to(device)` | `T.place(?t, ?device)` and `nn.place(?model, ?device, dtype)` |
| `DataLoader`, `transforms` | `loader`, `data`, `transform` |
| `safetensors.torch.save_file`, `load_file` | `safetensors.save`, `safetensors.load` / `load_checked`, `safetensors.load_sharded` / `load_sharded_checked` |
| `torch.autograd.functional.hvp` | `autograd.hessian_vector` |
| `torch.utils.checkpoint` | `autograd.checkpoint` |
| `GPT2Tokenizer` and other byte-level BPE tokenizers | `tokenizer.load`, `tokenizer.encode`, `tokenizer.decode` |
| `BertTokenizer` | `wordpiece.load`, `wordpiece.encode`, `wordpiece.sentence`, `wordpiece.decode` |
| `transformers.WhisperForConditionalGeneration`, `generate` | `whisper.build` with `whisper.hear`, `whisper.decode`, `whisper.likeliest`, `whisper.transcribe` |
| `transformers.WhisperFeatureExtractor` | `audio.log_mel` with `audio.whisper` |
| `torchaudio.load`, `torchaudio.functional.resample` | `audio.load`, `audio.resample` |
| `torch.multinomial` after top-k and top-p | `sample.pick` |

Three things work differently on purpose.

1. Nothing is hidden. There is no global graph, no garbage collector and no implicit device. A failed operation returns `nil` and leaves the reason on the tape.
2. A steady training loop allocates nothing after its first step, because a reset tape hands its buffers to the next pass.
3. Parameters are registered by name on a model, and a layer is a record of those parameters with a function that applies it. Writing a new layer needs no base class.

To load a PyTorch model, register the same layers under the names of its `state_dict` and call `safetensors.load` (or `safetensors.load_sharded` with `model.safetensors.index.json` for multi-shard checkpoints). Both stream 4 MiB chunks with per-file size limits (`FILE_MAX` = 64 GiB, `HEADER_MAX` = 100 MB, `SHARD_MAX` = 4,096, `ENTRY_MAX` = 1,048,576 and `SEEN_BYTES_MAX` = 100 MB cumulative across shards; `load_sharded_checked` caps the index at `min(limit, HEADER_MAX)` and each shard at `limit`). `load_sharded` refuses symlinks for the index file and every shard (and the parent directory itself on POSIX), requires lasting identities under `strict`, and re-validates Pass-2 chunks under `strict` or `int32` (failing closed on same-size in-place modification). Because `dep/std` opens files without POSIX `O_NONBLOCK`, avoid pointing loaders at untrusted FIFOs or named pipes, and materialize Hugging Face Hub `snapshots/<rev>/` symlink farms with `--local-dir` or dereferenced copies first. Linear, convolution, embedding, normalization and GRU parameters load as saved. Three things differ: an LSTM keeps one bias where PyTorch adds `bias_ih` and `bias_hh`, recurrent names carry no `_l0` suffix, and `nn.multihead` keeps separate query, key and value projections where PyTorch packs them into `in_proj_weight`. [The fixture script](../fixture/torch/make.py) shows a whole export.

Storage comes in five precisions: `double` (the default), `single`, `half`, `bfloat` and `int32`. Set `t.dtype = backend.DType.single{}` after initializing a tape to allocate new results in single precision. Call `nn.place(?model, ?device, dtype)` before registering layers to choose where and how parameters live. `ops.cast` converts between precisions and is differentiable between real ones.
