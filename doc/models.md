# Data, models and weights

[SMLL](../README.md) · [API reference](smll/README.md)

## Data

A `data.Dataset` is a context and a `fill` callback that writes example `i` as f64 host values into caller buffers, together with the example count, the feature and target shapes and the scratch bytes each call needs. `fill` must be safe to call from several threads at once. Owners keep their record at a stable address and expose the view in its `dataset` field.

| Source | Build | Release |
| --- | --- | --- |
| Host arrays, borrowed | `data.arrays(?a, features, targets, count, layout)` | nothing |
| Index selection over a parent, repeats allowed | `data.subset(?s, ?alloc, parent, indices, n)` | `data.subset_dnit(?s)` |
| Parts of one layout, end to end | `data.concat(?c, ?alloc, parts, n)` | `data.concat_dnit(?c)` |
| IDX features and targets files | `idx.open(?x, images, labels)` | `idx.dnit(?x)` |

IDX files are validated completely before use: the magic prefix, the element type, the rank, every dimension, a file length exactly matching the header and equal example counts. Examples are then read on demand with positioned reads.

A `transform.Transform` derives its output layout from its input and writes each example to a separate buffer. `transform.normalize`, `crop`, `flip` and `one_hot` cover per-channel scaling, padded random crops, horizontal mirroring and one-hot targets. A stage draws randomness only from the stream it receives, and `transform.stream(seed, epoch, position)` derives that stream, so augmentation is reproducible.

`loader.init(?l, ?alloc, dataset, stages, n, options)` starts `options.workers` threads that fill a ring of `options.depth` host staging batches ahead of the consumer. With no workers each batch is prepared on the consumer. Call `loader.begin(?l, epoch)` and then `loader.next(?l, ?t)` until it reports `done`. Each batch is uploaded to the tape's device as dense `[count, features...]` values in the tape precision, with targets as real values or int32 indices. The epoch order and every example's stream depend only on the seed, the epoch and the example's position, so batches are identical for any worker count. A tape failure keeps the batch for a retry after `T.reset`. A dataset failure ends the epoch. `loader.dnit` stops the workers after their current batch, joins them and frees every buffer, at any point of an epoch.

## Text

Start with `tokenizer.init_bytes(?tok)` for one id per byte, or train a vocabulary with `tokenizer.train_bpe(?tok, text, length, target)`. The target includes the 256 base bytes. Each pass counts adjacent pairs within GPT-2 word boundaries and merges the most frequent repeated pair, breaking ties by token id. This trainer scans the corpus once per merge and suits small datasets.

`tokenizer.save(?tok, vocab_path, merges_path)` writes GPT-2 vocabulary JSON and ranked merges. Both files are individually replaced atomically. Save them together with the model and reapply any special tokens or digit splitting after loading. Call `tokenizer.dnit(?tok)` when finished.

`tokenizer.load` reads a byte-level BPE vocabulary and merge list in the format GPT-2 publishes, and `tokenizer.encode` and `tokenizer.decode` convert between text and token ids, reproducing the ids Hugging Face produces for every text in the GPT-2 and chat demos' references. `tokenizer.special` makes a token such as `<|im_end|>` encode whole wherever text spells it, and `tokenizer.isolate_digits` cuts every digit into a piece of its own, as SmolLM2's tokenizer does. A vocabulary need not hold every byte: a byte without a token is dropped, as Hugging Face drops it when no unknown token is set.

```mach
var file: gguf.File;
val opened: err[gguf.Error] = gguf.open(?file, "model.gguf");
if (sel opened.err) { ret 0; }
fin { gguf.dnit(?file); }

var tok:      tokenizer.Tokenizer;
var specials: tokenizer_gguf.Specials;
val loaded:   err[gguf.Error] = tokenizer_gguf.load(?tok, ?file, ?specials);
if (sel loaded.err) { ret 0; }
fin { tokenizer.dnit(?tok); }
```

`tokenizer_gguf.load(?tok, ?file, ?specials)` (from `smll.text.tokenizer_gguf`) reads a `gpt2` byte-level BPE tokenizer from an open GGUF v3 file and returns `err[gguf.Error]`. It supports `gpt-2` (the default), `smollm` (individual digits) and `llama-bpe`/`llama3`/`llama-v3` (three-digit runs and whole-piece lookup before merges), described as `tokenizer.Pattern` values (`tokenizer.GPT2`, `tokenizer.SMOLLM`, `tokenizer.LLAMA3`). Control and user-defined tokens match verbatim in any text, so untrusted text can spell tokens such as `<|im_start|>`. Unsupported pre-tokenizers, normalization flags, malformed byte tokens and missing merges are rejected.

`sentencepiece_gguf.load(?sp, ?file, ?specials)` (from `smll.text.sentencepiece_gguf`) reads a `llama` SentencePiece tokenizer from an open GGUF v3 file and returns `err[gguf.Error]`. It merges by token score when scores are distinct, and falls back to merge rank from `tokenizer.ggml.merges` when scores are missing or all equal (refusing a file with neither). Unknown text falls back to `<0xXX>` byte tokens and then to the unknown token if stated. `decode` maps `▁` to a space and strips the single synthetic leading space when `add_space_prefix` is set; literal `▁` in input text therefore decodes to a space, as in SentencePiece. Control and user-defined tokens match verbatim in any text and re-arm the leading-space prefix. Both loaders fill a separate `Specials` record from `smll.text.tokenizer_meta` (re-exported by both loader modules: `bos`, `eos`, `unk`, `add_bos`, `add_eos`), leaving any id the file omits as `none`, and `encode` never injects BOS or EOS implicitly.

`wordpiece.load` reads a BERT `vocab.txt`. `wordpiece.encode` cleans text of control characters, lowercases it and strips its accents, cuts it at whitespace, punctuation and ideographs and cuts each word into the longest pieces the vocabulary holds, and `wordpiece.sentence` frames the result with `[CLS]` and `[SEP]` and cuts it to a limit. `wordpiece.keep_case` is for a cased vocabulary. The character tables are read out of the Hugging Face `tokenizers` library itself by the generator, since its own are older than current Unicode, and the result gave the same ids as that library on every line of an 8,408-line multilingual test.

`sample.pick(how, scores, count, ?rng, scratch)` chooses the next token from host scores. A `sample.Settings{temperature, top_k, top_p, min_p}` applies its fields in that order, and each reaches greedy choice at its own limit, so the zero record is greedy and a zero `top_p` is too. A zero `min_p` keeps everything. Start from `sample.tempered(t)` to sample the whole distribution and narrow it from there, or `sample.greedy()`. The caller provides `count` indices of scratch. Sampling skips NaNs and gives positive infinities equal mass before applying the sampling cutoffs. When every score is NaN or negative infinity, it returns index zero without advancing the random stream.

`sample.topk(scores, count, k, out_ids, out_scores)` writes the `k` highest-scoring indices and optionally their scores in descending rank order without allocating; `scores`, `out_ids` and `out_scores` must not overlap, and `out_scores` may be `nil` to skip copying scores. `sample.pick_top(how, ids, scores, count, ?rng)` chooses one index from such a pre-sorted shortlist without allocating: it keeps all `count` candidates in the shortlist when `how.top_k` is zero (narrowing further when `how.top_k` is nonzero and less than `count`), matches `sample.pick` bit-for-bit for explicit nonzero `top_k` (`sample.pick` vs `sample.topk` + `sample.pick_top`, not unbounded `top_k == 0` `pick`), returns `ids[0]` without advancing `rng` when greedy (permitting `rng == nil` when `!(how.temperature > 0.0)`), and returns zero without advancing `rng` when positive temperature is given with `rng == nil`, when `scores[0]` is NaN or negative infinity, or when empty or given `nil` pointers.

Upgrade note: canonical ordering for explicit `top_k` (including `top_k >= count`) can change seeded replay compared to `v0.20.0`. For example, with scores `[0.0, 0.1, 0.2, 0.3]`, `temperature = 1.0`, `top_k = 3`, `top_p = 1.0`, `min_p = 0.0`, and `rand.seed(11, 12, 13, 14)`, `v0.20.0` returned `2` and this version returns `3`.

`sample.penalize(penalties, scores, count, ids, seen, scratch)` lowers the scores of the tokens already chosen, and is called before `pick`. `sample.Penalties{repetition, frequency, presence}` are the usual three, and a zero one is off. The caller passes the tokens to count, so it decides how far back they reach and whether the prompt is among them.

## Image models

`smll.models.resnet` is the residual classifier of torchvision and timm: a 7 by 7 stem, a max pool, four stages of basic or bottleneck blocks with the stride on the 3 by 3 convolution, a mean over the feature map and a linear head.

```mach
val net: *resnet.ResNet = resnet.build(?model, resnet.resnet18(1000));
if (net == nil || !safetensors.load(?model, "model.safetensors")) { ret 0; }

val scores: *T.Tensor = resnet.logits(?tape, net, images);
```

`resnet.resnet18`, `resnet.resnet34` and `resnet.resnet50` give the standard shapes, and a `resnet.Config` written by hand sets the class count, input channels, stem width, the width and depth of each stage and the block kind. `resnet.build` registers every parameter and running statistic under torchvision's name, so published weights load without a mapping. `resnet.features` stops before the head and returns `[batch, features]`, which is what a new head for another task trains on.

On a training tape the network trains like any other. `resnet.freeze_statistics(net, 1)` keeps every batch normalization on its running statistics while it does, the usual way to fine-tune published weights on small batches, and `layer.frozen` does the same for one `nn.BatchNorm`. The stem and each block rewind the tape behind them, so an inference pass holds one block's intermediates at a time and a training pass only what backward reads.

For inference call `resnet.fold(net)` once the weights are loaded. It moves the scale of every batch normalization into the filters of the convolution before it and the shift into that convolution's bias, so the network computes the same scores up to rounding in fewer passes over its images. A folded network fails with a configuration error on a training tape, and with a stale error once something else has written its weights, so to train it or to load other weights build it again. A file saved from a folded network loads into one that is not folded and computes the same there. `nn.fold_conv2d`, `nn.fold_conv1d` and `nn.fold_conv_transpose2d` do this for one convolution and the `nn.BatchNorm` after it.

## Sentence encoders

`smll.models.bert` is the encoder of BERT, MiniLM and the sentence-embedding models built on them: token, position and segment vectors, then blocks of bidirectional attention and an exact-GELU perceptron, each normalized after it is added to its input.

```mach
var shape: bert.Config;
if (!bert.read(?alloc, "model/config.json", ?shape)) { ret 0; }

val net: *bert.Bert = bert.build(?model, shape);
if (net == nil || !safetensors.load(?model, "model/model.safetensors")) { ret 0; }

val vectors: *T.Tensor = bert.embed(?tape, net, tokens, nil, ?lengths[0], batch, bert.Pooling.mean{});
```

`tokens` is an int32 vector of `batch` sequences back to back, each filled to one length with the padding token, and `lengths` gives how much of each is real. `bert.encode` returns the hidden states `[batch, length, width]`, attention never reading the filler, and `bert.pool` reduces them to one unit vector per sequence: the mean over its own tokens, or the state of its first token with `bert.Pooling.first{}`. The dot product of two vectors is the cosine similarity. The segment argument takes an int32 vector for models that tell a first text from a second, and `nil` puts every token in the first. On a training tape the result carries gradients to every parameter.

## Speech

`smll.data.audio` turns sound into what a model hears, and `smll.models.whisper` is the Whisper family of speech recognizers: an encoder of two convolutions and attention blocks over log-mel features, and a decoder that attends to its own tokens and to the encoder.

```mach
var sound: audio.Sound;
var heard: audio.Sound;
if (!audio.load(?alloc, "talk.wav", ?sound) || !audio.resample(?sound, audio.WHISPER_RATE, ?heard)) { ret 0; }

val mel: audio.Mel = audio.whisper(shape.mels);
if (!audio.log_mel(mel, heard.samples, heard.count, 2 * shape.frames, features)) { ret 0; }

var dims: [3]usize       = [3]usize{1, shape.mels, 2 * shape.frames};
val h:    *whisper.Heard = whisper.hear(?tape, net, T.from(?tape, ?dims[0], 3, features, dims[1] * dims[2], 0));
if (h == nil || !whisper.transcribe(?work, net, h, ?rules, shape.positions, ?tokens)) { ret 0; }
```

`audio.load` reads a WAV file of integer or floating samples into one channel, averaging the channels of a file with several, and `audio.resample` changes its rate through a windowed sinc filter that removes what the new rate cannot carry. `audio.log_mel` computes the features of Whisper's feature extractor: frames under a Hann window, the power of each frequency gathered into the mel bands `audio.filters` builds, and the logarithm of that held within eight powers of ten of the loudest. It works in double precision, where the path Hugging Face takes when PyTorch is installed works in single and differs from its own double precision path by 0.00003.

`whisper.read` and `whisper.rules` take a model's dimensions and its decoding rules from `config.json`: the tokens every transcription opens with, the ones never said, the ones not said first and the one that ends it. `whisper.build` registers the parameters under Hugging Face's names. `whisper.hear` encodes thirty seconds of features and prepares what each decoder block attends to, `whisper.likeliest` picks the likeliest of some tokens after a prefix, which is how the language is told, and `whisper.transcribe` decodes greedily on a second tape that it resets for every token. `whisper.decode` returns the scores after every position of whole sequences, and on a training tape carries gradients to every parameter of both halves, so the model fine-tunes like any other.

## Language models

`smll.models.llama` is the decoder that Llama, SmolLM2, TinyLlama and their relatives share: RMS normalization, rotary positions, attention whose key and value heads may be fewer than its query heads, a gated SiLU perceptron and a vocabulary projection. A Hugging Face config with `tie_word_embeddings: true` reuses the embedding table. Otherwise the loader requires `lm_head.weight`. For a hand-built `llama.Config`, set `untied` to request a separate head.

```mach
var shape: llama.Config;
if (!llama.read(?alloc, "model/config.json", ?shape)) { ret 0; }

if (!nn.defer(?model)) { ret 0; }
val net: *llama.Llama = llama.build(?model, shape);
if (net == nil || !safetensors.load(?model, "model/model.safetensors")) { ret 0; }
```

`llama.read` takes the dimensions from a Hugging Face `config.json`, and `llama.build` registers every parameter under the name the published `model.safetensors` gives it, so loading needs no mapping. The reader rejects unsupported activations, projection biases, head depths and rotary scaling or interleaving.

There are two ways to run it:

- `llama.logits(?t, net, tokens, batch)` is the whole differentiable pass, `[batch, positions, vocabulary]`, for training and for scoring text. It rewinds after every block, so on a training tape only the values that backward reads stay. With `net.frugal` set, a training tape recomputes each block during backward instead of keeping those, which takes 780 MiB instead of 1241 for a step of adapters on SmolLM2-135M over 4 windows of 128 tokens and fits 1.7B adapters on an 8 GB card.
- A `llama.Session` generates. `llama.open` reserves room on the device for the keys and values of a number of positions in the compute precision; `llama.open_with` selects a separate cache precision — either another real format (mixed-precision KV cache) or `B.DType.int8{}` for per-`(position, head)` symmetric `int8` quantization with one accumulation-precision scale per `(position, head)` (`llama.cache_supports` checks whether a device supports every required operation for native products, `llama.cache_supports_with` checks a specific `T.Autocast` policy, and `s.kept.dtype` stays the real compute precision so cached rotary angles stay real). `llama.feed(?s, ids, count, scores)` takes the whole conversation, compares it with the tokens the session holds and computes only what follows their shared prefix, so an edited, shortened or new conversation needs no special handling. `llama.feed_argmax(?s, ids, count, next, score_out)`, `llama.feed_topk(?s, ids, count, k, out_ids, out_scores)` and `llama.feed_sample(?s, ids, count, how, rng, next)` avoid downloading the full vocabulary when the device supports selection: `llama.feed_argmax`, `llama.feed_topk`, and `llama.feed_sample` (when greedy or `how.top_k > 0`) probe `backend.supports` for `argmax` or `topk` on the effective last-token output precision with `int32` indices, fail closed with `T.Error.backend` on invalid returned indices (without writing outputs, advancing `rng` or advancing `s.seen`), and fall back cleanly to a host full-score download and `sample.topk` / `sample.pick_top` otherwise; `llama.feed_sample` with `how.temperature > 0.0 && how.top_k == 0` skips probing and downloads full scores directly for `sample.pick`. `llama.restart` forgets everything. `llama.save` and `llama.restore`, sized by `llama.state_bytes`, copy a range of positions and their token IDs to host memory and back in the session's cache format (codes followed by scales when `int8`, downloading codes in one transfer and scales in a second). For several conversations that take turns, a `llama_cache.Store` keeps them in host memory up to a byte limit, and what they begin with only once. `llama_cache.restore` before `llama.feed` brings a session as far as the store can, and `llama_cache.save` after it keeps what is new. A store belongs to one model, compute precision, product precision, cache precision, and thread. When the model's weights change, release it and start another. Long unseen suffixes are processed in bounded chunks of up to 512 tokens, resetting `s.work` between chunks and running the output projection only on the last token. Sessions cache rotary angles alongside keys and values. Long causal prompts on inference tapes use online softmax over 128 by 128 tiles, so no full attention matrix is needed. Use `nn.causal_attention_offset` for a query block starting partway through a key history.
- A `llama_batch.Batch` generates several sequences at once, each at its own length. `llama_batch.open(?b, l, dtype, sequences, capacity, blocks)` reserves one pool of blocks of 16 positions, so memory follows the tokens in use rather than the longest sequence times their number. `llama_batch.feed(?b, turns, count)` takes one `Turn` for each sequence that goes on, with the same meaning as `llama.feed`, and computes the new tokens of all of them together. Each `Turn` can request full vocabulary scores (`scores`), device-side top-k selection (`top_k`, `top_ids` and optional `top_scores`, leaving `scores` `nil` to skip full scores), or both; `llama_batch.feed` groups matching `top_k` requests, probes `backend.supports` on the effective output precision with `int32` indices, fails closed on invalid returned indices, and falls back to host `sample.topk` without overwriting `b.scores` when unsupported. Sequences that begin alike share the blocks one of them computed, and `llama_batch.forget` frees a sequence while its blocks stay for later ones until the pool needs them. A feed that needs more blocks than there are fails with `T.Error.allocation` and leaves the sequences usable. New tokens share passes of up to 512, so feed a long prompt in parts, without scores until the last, to keep the others going meanwhile. A pass reads the keys and values of every sequence through a copy in the order of its tokens, or directly from the pool when a caller attaches a custom paged-KV decode attention hook via `Batch.decode` (`llama_batch.DecodeAttention` and `llama_batch.Decode`). On Vulkan, `paged.open(device, ?p)` and `b.decode = paged.decode(?p)` from `smll_be_vk.paged` attach one. SmolLM2-360M in `half` with 16-bit products on an RTX 2080 SUPER then generates 963 tokens a second for 32 sequences of about 500 tokens, 726 for 16, 277 for 4 and 102 for one, against 622, 518, 251 and 96 through the copy. On a CPU 8 sequences of SmolLM2-135M in `single` get 128, and one alone 31.
- `nn.cache` is the store behind it and behind `whisper.transcribe`, for a decoder of your own. `cache.reserve` makes room for the keys and values of a number of blocks and positions, and `cache.extend` writes the rows of one pass and returns every row held.

Set `work.autocast` before initializing a prefix store or feeding a batch. Keys and values depend on the effective product precision as well as the compute precision. Changing product precision makes `llama.feed` recompute the whole sequence. A store rejects incompatible sessions with `T.Error.configuration`, as does a batch with any blocks left in its pool, even after `forget`. Open a new batch to change precision. Raw snapshots contain no precision metadata, so restore them only with the same model and precisions.

A session in `single` over weights stored in `half` or `bfloat` can multiply in their precision. Set `s.work.autocast = T.Autocast.bfloat{}`, or `half`, after `llama.open`. The operands and results of the projections are then rounded to it, while attention, normalization and the cache stay in `single`. This pays on a device that multiplies 16-bit matrices faster. SmolLM2-1.7B in `bfloat` on an RTX 2080 SUPER reads 470 tokens in 149 ms instead of 403 and takes 17 ms for each later token instead of 31. The scores of 4096 positions change by 0.045 on average, and 4031 keep their most likely token. The perplexity of SmolLM2-135M, 360M and 1.7B over two texts stays within 0.1%. Prefer `bfloat` there, which is as fast as `half` for a prompt and faster for each token after it. On the CPU leave it off, since the conversions cost more than they save. [The chat demo](../demo/chat) does this by default on Vulkan with `--compact`, and [the evaluation demo](../demo/eval) measures it with `--narrow`.

`llama.pack(?small, net, quant.Format.int4{})` copies a loaded model for inference with every projection of its blocks packed to four bits, asymmetric four bits with `int4_min`, or eight with `int8`. `small` is an empty `nn.Model` placed where the copy should live, which may be another device than the source's. The copy shares nothing with the source, so `nn.dnit(?model)` can follow at once, and `logits` and sessions run on it unchanged. Embeddings, normalizations, a separate output projection and any adapters are copied dense, and `llama.bytes` reports what the weights take. A training tape is refused. [INT8 and INT4 weights](quantization.md) helps you choose a format.

`llama.adapt(?extra, net, llama.attention(), rank, alpha)` adds LoRA adapters to the chosen projections of every block, the query and value projections here and all seven with `llama.every()`. The adapters are registered on a model of the caller's under PEFT's names, so after `nn.freeze_all(?base)` an optimizer over `extra` trains them alone and `safetensors.save(?extra, path)` writes a file PEFT loads. A fresh adapter changes nothing, and a second test loads the adapter file PEFT writes and requires the logits PEFT computes.

To write another architecture, register parameters with `nn.parameter` under the names of its weights file, fill fresh ones with `nn.uniform`, and compose `ops` in a forward function. [The module](../src/models/llama.mach) is about 1,000 lines before its tests and uses nothing private to the library.

## Saving weights

Call `nn.defer(?model)` before building a model whose weights come from a file. Its parameters are then neither drawn nor cleared, which saves many seconds for a large model. Using, reading or saving one fails with `T.Error.unloaded` until a load succeeds. A new head registered after that is drawn as usual. A loader of your own calls `nn.loaded(?model)` once it has written every parameter.

`safetensors.save` and `safetensors.load` exchange weights by parameter name with other tools. Each tensor keeps its storage precision on save and converts to the parameter's precision on load. `safetensors.load` and `safetensors.load_checked` stream regular files without holding a full copy of the archive in host memory, reading straight into equal-precision host-mapped storage and streaming bounded stretches otherwise. A loading model may register its parameters in any order, and tensors it lacks are ignored. Escaped names are decoded before matching, and the loader checks UTF-8, distinct names, matching layouts, and contiguous nonoverlapping payloads across the archive. Files must be regular files of at most 64 GiB, with headers up to 100 MB, 1,048,576 entries, and 65,536 metadata fields. Use `safetensors.load_checked(?model, path, byte_limit, 1)` to lower the file limit and reject nonfinite values or overflow during conversion (integer destinations — `int32`, `int8`, and `uint8` — are always checked). Ordinary loading preserves floating-point bit patterns at equal precision.

For multi-file Hugging Face checkpoints, `safetensors.load_sharded(?model, index_path)` and `safetensors.load_sharded_checked(?model, index_path, limit, strict)` take a `model.safetensors.index.json` with shard files beside it, up to 4,096 shards, 1,048,576 tensor entries, and 100 MB of tensor names across the checkpoint. In `load_sharded_checked`, `limit` applies per file (the index itself is capped at 100 MB). Shard names must be plain single filenames, and symlinks are refused for the index file, every shard, and on POSIX the parent directory itself; materialize Hugging Face Hub cache directories (`snapshots/<rev>/`) with `--local-dir` or dereferenced copies before loading. Source files must not be modified in place during the call. Validation and confinement failures leave the model unchanged; a read or device failure during transfer can leave some parameters replaced, so load the model again before use.

```mach
var file: gguf.File;
val opened: err[gguf.Error] = gguf.open(?file, "model.gguf");
if (sel opened.err) { ret 0; }
fin { gguf.dnit(?file); }

var shape: llama.Config;
val meta: err[gguf.Error] = llama_gguf.read_gguf(?file, ?shape);
if (sel meta.err) { ret 0; }

if (!nn.defer(?model)) { ret 0; }
val net: *llama.Llama = llama.build(?model, shape);
if (net == nil) { ret 0; }
val loaded: err[gguf.Error] = llama_gguf.load_gguf(?model, net, ?file);
if (sel loaded.err) { ret 0; }
```

`smll.format.gguf` streams GGUF v3 files and buffers with positioned reads, recognizes all 20 standard GGML tensor types (refusing unsupported ones with `gguf.Error.unsupported_dtype`, printable via `gguf.dtype_name`), and loads `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, and `Q6_K` weights. Quantized checks always verify scale (and minimum for `Q4_1`, `Q5_1`, `Q4_K`, and `Q5_K`, or the trailing scale at byte offset 208 for `Q6_K`) finiteness, and check every dequantized value when loading into `half` or integer destinations (`int32`, `int8`, and `uint8`). `llama_gguf.read_gguf` and `llama_gguf.load_gguf` return `err[gguf.Error]` so callers can inspect the exact failure (including `unsupported_dtype` and `nonfinite`), reject unsupported settings, extra tensors, and models with LoRA adapters, and unpermute rotary rows in `attn_q` and `attn_k`. Call `load_gguf` before `llama.adapt`. For inference, build a deferred packed model with `llama_gguf.build_packed_gguf(?model, ?file, ?net)` to pick each projection's format from its tensor type via `gguf.packed_format` (`Q4_0` to `int4`; `Q4_1` and `Q4_K` to `int4_min`, falling back to `int8` when `quant.supports` reports the target device does not support `int4_min`; `Q8_0`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, and floating-point types to `int8`), with `llama.build_packed_with(?model, shape, choose, context)` for custom per-layer formats, or with `llama.build_packed(?model, shape, format)` for a uniform format, and pass it to `llama_gguf.load_gguf(?model, net, ?file)`: the loader validates the full file first and then streams block projections directly into each `quant.Matrix` via `gguf.pack_tensor(f, info, m, head_dim)` without dense staging. `Q4_0` to `int4` and `Q8_0` to `int8` are the lossless direct block transcodes, negating the scale and complementing codes (`~byte` for `Q4_0`, `byte ^ 0x7f` for `Q8_0`) to emit negative scales and top codes (`15` / `255`) directly with no fallback. `Q4_1` and `Q4_K` to `int4_min` transcode directly keeping their original 4-bit codes while rounding only `(scale, min)` to `bfloat16` (rounded to nearest-even, refusing non-finite rounded values). `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, floating-point types, and mismatched quantized targets (such as `Q4_0` to `int8`, `Q8_0` to `int4`, or `Q4_1`/`Q4_K` to `int4`/`int8`) dequantize or widen in bounded chunks and encode into `quant.Matrix`. Validation failures leave the model unchanged (or unloaded); read or device failures during transfer can leave some parameters replaced, so load again before use; source files must not be modified in place during the call.

`io.save` and `io.load` use a compact versioned format keyed by registration order and shapes. Version 2 stores each tensor in its original precision and reads version 1 weights. Recreate the same architecture in the same order before loading.

For training, call `io.save_checkpoint` after an optimizer step and with no active `optim.Plan`. Use unique, nonempty parameter names. Recreate the model with the same names, shapes, registration order and precisions. Initialize the optimizer with matching per-parameter method kinds and slot counts over the same parameters, restore any later freeze or thaw choices and call `io.load_checkpoint`. Checkpoints emit version 3 when no parameter has an assigned group and version 4 otherwise. Version 4 stores per-parameter method metadata, group assignment flags, rate multipliers and hyperparameters and restores `s.group` without requiring callers to repeat `optim.assign`. Version 3 is accepted only for single-method optimizers matching `o.method`. Older checkpoints are rejected because they lack the information needed to match optimizer slots to parameters. Restoring clears cached gradient-norm proofs via `optim.reset_proofs`, restores weights, learning rate, step counts, optimizer state and the model random stream, and clears accumulated gradients. Keep the dataset cursor and any independent random streams in your training program. The schedule, warmup and clipping are configuration, set again after `optim.init` or `optim.init_with`.
