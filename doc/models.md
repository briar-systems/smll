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

`wordpiece.load` reads a BERT `vocab.txt`. `wordpiece.encode` cleans text of control characters, lowercases it and strips its accents, cuts it at whitespace, punctuation and ideographs and cuts each word into the longest pieces the vocabulary holds, and `wordpiece.sentence` frames the result with `[CLS]` and `[SEP]` and cuts it to a limit. `wordpiece.keep_case` is for a cased vocabulary. The character tables are read out of the Hugging Face `tokenizers` library itself by the generator, since its own are older than current Unicode, and the result gave the same ids as that library on every line of an 8,408-line multilingual test.

`sample.pick(how, scores, count, ?rng, scratch)` chooses the next token from host scores. A `sample.Settings{temperature, top_k, top_p}` applies its fields in that order, and each reaches greedy choice at its own limit, so the zero record is greedy and a zero `top_p` is too. Start from `sample.tempered(t)` to sample the whole distribution and narrow it from there, or `sample.greedy()`. The caller provides `count` indices of scratch. Sampling skips NaNs and gives positive infinities equal mass before applying the sampling cutoffs. When every score is NaN or negative infinity, it returns index zero without advancing the random stream.

## Image models

`smll.models.resnet` is the residual classifier of torchvision and timm: a 7 by 7 stem, a max pool, four stages of basic or bottleneck blocks with the stride on the 3 by 3 convolution, a mean over the feature map and a linear head.

```mach
val net: *resnet.ResNet = resnet.build(?model, resnet.resnet18(1000));
if (net == nil || !safetensors.load(?model, "model.safetensors")) { ret 0; }

val scores: *T.Tensor = resnet.logits(?tape, net, images);
```

`resnet.resnet18`, `resnet.resnet34` and `resnet.resnet50` give the standard shapes, and a `resnet.Config` written by hand sets the class count, input channels, stem width, the width and depth of each stage and the block kind. `resnet.build` registers every parameter and running statistic under torchvision's name, so published weights load without a mapping. `resnet.features` stops before the head and returns `[batch, features]`, which is what a new head for another task trains on.

On a training tape the network trains like any other. `resnet.freeze_statistics(net, 1)` keeps every batch normalization on its running statistics while it does, the usual way to fine-tune published weights on small batches, and `layer.frozen` does the same for one `nn.BatchNorm`. On an inference tape each block rewinds the tape behind it, so a pass holds one block's intermediates at a time.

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

`smll.audio` turns sound into what a model hears, and `smll.models.whisper` is the Whisper family of speech recognizers: an encoder of two convolutions and attention blocks over log-mel features, and a decoder that attends to its own tokens and to the encoder.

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

val net: *llama.Llama = llama.build(?model, shape);
if (net == nil || !safetensors.load(?model, "model/model.safetensors")) { ret 0; }
```

`llama.read` takes the dimensions from a Hugging Face `config.json`, and `llama.build` registers every parameter under the name the published `model.safetensors` gives it, so loading needs no mapping. The reader rejects unsupported activations, projection biases, head depths and rotary scaling or interleaving.

There are two ways to run it:

- `llama.logits(?t, net, tokens, batch)` is the whole differentiable pass, `[batch, positions, vocabulary]`, for training and for scoring text. On an inference tape it rewinds after every block. With `net.frugal` set, a training tape recomputes each block during backward instead of keeping its intermediates, which takes a third less device memory in the fine-tune demo and is what fits 1.7B adapters on an 8 GB card.
- A `llama.Session` generates. `llama.open` reserves the keys and values of a number of positions on the device, `llama.feed(?s, ids, count, scores)` takes the conversation so far and computes only the tokens it has not seen, and `llama.restart` forgets it. Each call processes the unseen suffix together. Sessions cache rotary angles alongside keys and values. Long causal prompts on inference tapes use online softmax over 128 by 128 tiles, so no full attention matrix is needed. Use `nn.causal_attention_offset` for a query block starting partway through a key history.

A test builds a small model from weights PyTorch initialized and requires `LlamaForCausalLM`'s logits, from the batched pass and from a session fed one token at a time.

`llama.adapt(?extra, net, llama.attention(), rank, alpha)` adds LoRA adapters to the chosen projections of every block, the query and value projections here and all seven with `llama.every()`. The adapters are registered on a model of the caller's under PEFT's names, so after `nn.freeze_all(?base)` an optimizer over `extra` trains them alone and `safetensors.save(?extra, path)` writes a file PEFT loads. A fresh adapter changes nothing, and a second test loads the adapter file PEFT writes and requires the logits PEFT computes.

To write another architecture, register parameters with `nn.parameter` under the names of its weights file, fill fresh ones with `nn.uniform`, and compose `ops` in a forward function. [The module](../src/models/llama.mach) is 800 lines with its tests and uses nothing private to the library.

## Saving weights

`safetensors.save` and `safetensors.load` exchange weights by parameter name with other tools. Each tensor keeps its storage precision on save and converts to the parameter's precision on load. A tensor already in that precision moves as bytes and others convert a megabyte-scale stretch at a time through `T.unpack_range`, so the 3.4 GB of a 1.7B-parameter model reach the GPU in about three seconds once the file is in the page cache. A loading model may register its parameters in any order, and tensors it lacks are ignored. `safetensors.load` and `safetensors.load_checked` stream regular files through a single reused 4 MiB chunk buffer instead of reading the whole archive into memory at once. The loader checks each requested tensor’s layout before changing any parameters. Escaped names are decoded before matching. The loader checks UTF-8, distinct names and contiguous, nonoverlapping payloads across the archive. Files must be regular files of at most 64 GiB (`FILE_MAX`). Headers are limited to 100 MB (`HEADER_MAX`), 1,048,576 entries (`ENTRY_MAX`) and 65,536 metadata fields. Use `safetensors.load_checked(?model, path, byte_limit, 1)` to lower the file limit and reject nonfinite values or overflow during conversion (int32 destinations are always checked). Ordinary loading preserves floating-point bit patterns at equal precision.

For multi-file Hugging Face checkpoints, `safetensors.load_sharded(?model, index_path)` and `safetensors.load_sharded_checked(?model, index_path, limit, strict)` read `model.safetensors.index.json` and stream up to 4,096 sibling shard files (`SHARD_MAX`) with a cumulative cap of 1,048,576 tensor entries (`ENTRY_MAX`) and 100 MB of retained non-metadata tensor names (`SEEN_BYTES_MAX`) across all shards. In `load_sharded_checked`, `limit` applies per file: the index JSON is capped at `min(limit, HEADER_MAX)` and each opened shard must be a regular file of at most `limit` bytes (up to `FILE_MAX = 64 GiB`). At most one file descriptor under the pinned parent directory is open at a time, Pass 1 validates every shard and strict constraint inside a per-shard scratch tape before any parameter is written (requiring lasting file identities under `strict`), and Pass 2 reopens each used shard, verifies its recorded identity and size, and re-validates each chunk under `strict` or `int32` (failing closed on same-size in-place modification) before streaming 4 MiB chunks. Shard names must be single plain filenames (no `/`, `\`, `:`, `.`, `..`, control bytes, or length over 255), and symlinks are refused for the index file and every shard (and the parent directory itself on POSIX). Note that `dep/std` opens files without POSIX `O_NONBLOCK`, so callers should not point loaders at untrusted FIFOs or named pipes. Because Hugging Face Hub cache directories (`snapshots/<rev>/`) store symlink farms into `blobs/`, materialize checkpoints with `--local-dir` or dereferenced copies before calling `load_sharded`.

`io.save` and `io.load` use a compact versioned format keyed by registration order and shapes. Version 2 stores each tensor in its original precision and reads version 1 weights. Recreate the same architecture in the same order before loading.

For training, call `io.save_checkpoint` after an optimizer step. Use unique, nonempty parameter names. Recreate the model with the same names, shapes, registration order and precisions. Initialize the same optimizer method over the same parameters, restore any later freeze or thaw choices and call `io.load_checkpoint`. Version 3 rejects older training checkpoints because they lack the information needed to match optimizer slots to parameters. The checkpoint restores weights, learning rate, step counts, optimizer state and the model random stream. It clears accumulated gradients. Keep the dataset cursor and any independent random streams in your training program. The schedule, warmup and clipping are configuration, set again after `optim.init`.
