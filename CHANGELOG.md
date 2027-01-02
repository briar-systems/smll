# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Each release groups its entries under `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed` and `Security`, and marks a breaking change inside the entry.

## [Unreleased]

## [0.29.0] - 2027-01-02

### Added

- In-process `dist.rendezvous` groups now support blocking `dist.all_to_all` for equal splits ([#338](https://github.com/briar-systems/smll/issues/338), [#340](https://github.com/briar-systems/smll/pull/340)) and `dist.all_to_all_v` for variable splits ([#339](https://github.com/briar-systems/smll/issues/339), [#343](https://github.com/briar-systems/smll/pull/343)). Pack input by destination rank and read output by source rank. For variable splits, pass `nil` for a tensor when its counts sum to zero. Both operations preserve the bits of all seven tensor types and require separate input and output storage.
- TCP and Vulkan groups leave both operations unbound and return `Error.configuration` locally. For version-based installs with SMLL 0.29.x, use [smll-be-vulkan 0.24.3](https://github.com/briar-systems/smll-be-vulkan/releases/tag/v0.24.3) or a later compatible release.

## [0.28.0] - 2027-01-01

### Added

- TCP groups now support blocking `dist.send` and `dist.recv` between two ranks. Transfers preserve the bits of all seven tensor types and do not advance the collective sequence ([#297](https://github.com/briar-systems/smll/issues/297), [#333](https://github.com/briar-systems/smll/pull/333)).

### Changed

- Joining a multi-rank TCP group now opens a stream in each direction between every pair of ranks, even for collective-only jobs. Upgrade all ranks together and allow connections to temporary ports on every rank. Use only loopback or a trusted private network. See [TCP bootstrap](https://github.com/briar-systems/smll/blob/v0.28.0/doc/dist.md#bootstrap-p2p-mesh-setup).
- The Vulkan demos now use smll-be-vulkan 0.24.0 ([#332](https://github.com/briar-systems/smll/pull/332)). For version-based installs with SMLL 0.28.x, use [smll-be-vulkan 0.24.1](https://github.com/briar-systems/smll-be-vulkan/releases/tag/v0.24.1) or a later compatible release.

## [0.27.0] - 2026-12-31

### Added

- Blocking multi-process TCP bootstrap rendezvous and collectives (`smll.dist.tcp`: `listen`, `close_listener`, `join_listener`, `join`, `Config`, `Listener`, `all_reduce`, `all_gather`, `reduce_scatter`, `broadcast` over star topology with `smll.dist.common` fixed-rank-order reductions, `r2_ack`, and fault-reply RST mitigation) ([#297](https://github.com/briar-systems/smll/issues/297), [#323](https://github.com/briar-systems/smll/pull/323)).
- For version-based installs with Vulkan, use [smll-be-vulkan 0.24.0](https://github.com/briar-systems/smll-be-vulkan/releases/tag/v0.24.0) or a later compatible release.

### Changed

- `dist.sync_gradients` now buckets eligible same-dtype gradients into deterministic 16 MiB device-side buffers with zero host copies while taking a direct fast path for single or oversized parameters ([#326](https://github.com/briar-systems/smll/issues/326), [#327](https://github.com/briar-systems/smll/pull/327)).
- Staged reductions in `smll.dist.common` now iterate over 256-element cache blocks one rank at a time with comptime operator specialization, zero-scratch pair fast paths, and exact scalar overlap fallbacks, enabling auto-vectorization on `x86-64` and `x86-64-v3` while preserving bit-exact results ([#329](https://github.com/briar-systems/smll/issues/329), [#330](https://github.com/briar-systems/smll/pull/330)).

## [0.26.0] - 2026-12-31

### Added

- `nn.grouped_conv1d` supports arbitrary channel groups and asymmetric left and right padding for depthwise causal 1D convolutions while keeping `nn.conv1d` and `nn.convolve1d` compatible ([#319](https://github.com/briar-systems/smll/issues/319)).
- `io.restore_matching`, `io.RestoreOptions`, and `io.RestoreStats` provide opt-in name-matched subset checkpoint restore for v3 and v4 checkpoints while leaving `io.restore` and `io.load_checkpoint` unchanged and fail-closed. `optim.FOREIGN` is now exported as the shared sentinel version ([#318](https://github.com/briar-systems/smll/issues/318)).
- For version-based installs with Vulkan, use [smll-be-vulkan 0.23.0](https://github.com/briar-systems/smll-be-vulkan/releases/tag/v0.23.0) or a later compatible release.

### Fixed

- `muon_norm` now triggers peak rescaling whenever `@norm < floor` so tiny `single` gradients whose squares underflow to exact zero still normalize properly while exact-zero gradients stay decay-only. Added `optim.MAX_MUON_STEPS = 64` and validated `u64` step counts before narrowing in `io.decode_method` ([#311](https://github.com/briar-systems/smll/issues/311), [#317](https://github.com/briar-systems/smll/pull/317)).

## [0.25.0] - 2026-12-31

### Added

- Distributed gradient synchronization (`dist.sync_gradients`), two-phase optimizer plans (`optim.prepare`, `optim.commit`, `optim.discard`, `optim.Plan`, `optim.Prepared`, `optim.scaler_valid`, `optim.scaler_update`), and consensus stepping (`dist.step`, `dist.scaled_step`, `dist.step_name`, `dist.StepOutcome`) coordinate optimizer steps across ranks. `io.checkpoint`, `io.restore`, `io.save_checkpoint`, and `io.load_checkpoint` reject nil arguments and active plans ([#296](https://github.com/briar-systems/smll/issues/296)).
- Per-parameter mixed-method groups (`optim.init_with`, `optim.Choose`, `optim.parameter_method`, `optim.same_kind`, `optim.valid_method`, `optim.reset_proofs`), checkpoint v4 preserving group assignments and method parameters while keeping v3 for ungrouped runs, and the Muon optimizer (`optim.Muon`, `optim.muon`) for 2D weight matrices ([#311](https://github.com/briar-systems/smll/issues/311)).
- For version-based installs with Vulkan, use [smll-be-vulkan 0.22.4](https://github.com/briar-systems/smll-be-vulkan/releases/tag/v0.22.4) or a later compatible release.

### Changed

- Clarified `ops.gradient_type` documentation to distinguish fresh gradient allocation precision from reused gradient storage ([#307](https://github.com/briar-systems/smll/issues/307)).

## [0.24.0] - 2026-12-30

### Added

- The in-process CPU rendezvous now supports `all_gather`, `reduce_scatter` and `broadcast`. Both `all_reduce` and `reduce_scatter` support sum, mean, min and max on `double`, `single`, `half`, `bfloat` and `int32`. The [two-rank example](https://github.com/briar-systems/smll/tree/v0.24.0/demo/dist) shows how to use the collectives in a row-parallel linear layer ([#294](https://github.com/briar-systems/smll/issues/294)).
- `smll.dist.send` and `recv` copy tensors bit for bit across two ranks for all seven dtypes. Each direction has its own sequence counter, so transfers do not advance the collective sequence. See the [failure and retry rules](https://github.com/briar-systems/smll/blob/v0.24.0/doc/dist.md#failure-handling) ([#295](https://github.com/briar-systems/smll/issues/295)).
- For version-based installs with Vulkan, use [smll-be-vulkan 0.22.2](https://github.com/briar-systems/smll-be-vulkan/releases/tag/v0.22.2) or a later compatible release.

## [0.23.0] - 2026-12-30

### Added

- `smll.dist.all_reduce` computes a blocking sum or mean across threads in one process. The CPU rendezvous stages full dense `single` tensors and accumulates in rank order in `f64`. Each rank can use a separate destination or reduce in place. See the [two-rank example](https://github.com/briar-systems/smll/tree/v0.23.0/demo/dist) ([#293](https://github.com/briar-systems/smll/issues/293)).
- A rejected preflight leaves destinations untouched and lets the group try again. A timeout faults the group. If a failure occurs after writes begin, the affected destinations become unusable and their versions do not advance.
- For version-based installs with Vulkan, use [smll-be-vulkan 0.22.1](https://github.com/briar-systems/smll-be-vulkan/releases/tag/v0.22.1) or a later compatible release.

## [0.22.0] - 2026-12-30

### Added

- `tensor.reset_phase` lets sequential passes on one tape reuse buffers across a bounded training cycle. It invalidates local tensors and bindings like `tensor.reset`. Call `tensor.reset` after the last phase of each cycle to release spares unused for the whole cycle. Existing reset behavior is unchanged ([#289](https://github.com/briar-systems/smll/issues/289)).
- For version-based installs with Vulkan, use [smll-be-vulkan 0.21.2](https://github.com/briar-systems/smll-be-vulkan/releases/tag/v0.21.2) or a later compatible release.

### Changed

- Batched Llama decoding reuses buffers for selected token IDs and optional scores across decode steps instead of allocating them for every feed ([#286](https://github.com/briar-systems/smll/issues/286)).

## [0.21.0] - 2026-12-30

### Added

- `ops.argmax` and `ops.topk` return values and `int32` indices along a tensor axis. The CPU backend implements both commands. Equal scores prefer the lower index and NaNs rank last ([#153](https://github.com/briar-systems/smll/issues/153)).
- `llama.feed_argmax`, `llama.feed_topk`, `llama.feed_sample` and `llama_batch.Turn.top_k` can return selections without transferring the full vocabulary on supporting devices. Other devices use host selection. For version-based installs with Vulkan, use smll-be-vulkan 0.21.1 or a later compatible release.
- `sample.topk` ranks host scores and `sample.pick_top` samples a ranked shortlist. `demo/chat` accepts `--top-k`.

### Changed

- **Seeded replay:** `sample.pick` now draws in canonical rank order for any nonzero `top_k`, including `top_k >= count`. The same seed can produce different tokens than in 0.20.0. Unbounded sampling (`top_k == 0`) is unchanged.
- `demo/eval` uses greedy selection for decode throughput. Perplexity still uses full scores.

## [0.20.0] - 2026-12-29

### Added

- `llama.open_with` selects the KV cache precision independently of compute precision. With 64 values per head and one `single` scale, `int8` uses 68 bytes instead of 128 for `half` or `bfloat`, a 46.875% saving. `llama.open` keeps its existing defaults. `llama_cache.Store` preserves codes and scales and checks that session precisions match ([#161](https://github.com/briar-systems/smll/issues/161)).
- `llama.cache_supports` checks native products and `llama.cache_supports_with` checks a specific autocast policy. `nn.cache.reserve_as` allocates a cache in a chosen precision.
- `demo/eval --kv single|half|bfloat|int8` scores through a session and reports cache bytes, perplexity and logit error. For version-based installs, use smll-be-vulkan 0.20.2 or a later compatible release. Vulkan int8 caches require 8-bit storage buffer support.

### Fixed

- Int8 KV values just below half a step in magnitude round to zero. Exact ties still round away from zero ([#282](https://github.com/briar-systems/smll/issues/282)).

## [0.19.0] - 2026-12-29

### Added

- `tensor.download_rows` splits a tensor's logical row-major values into equal rows in separate host buffers, with at most one device read even for strided views ([#277](https://github.com/briar-systems/smll/issues/277)).

### Changed

- Contiguous tensor downloads, including views with a nonzero offset, use `backend.cpu.lanes.host_values` to widen values without per-element coordinate division. On x86-64 with AVX2 and F16C, it converts four `half` values at a time ([#276](https://github.com/briar-systems/smll/issues/276)).
- `llama_batch.feed` writes scores directly into each `Turn.scores` buffer. For 16 sequences with 49,152 scores each, this saves a 6 MiB host write and a 6 MiB read per step. `demo/eval` reuses `Batch.scores` instead of allocating another array ([#277](https://github.com/briar-systems/smll/issues/277)).
- The demos use smll-be-vulkan 0.20.0 with a local SMLL checkout. Projects that install both packages by version need smll-be-vulkan 0.20.1 or a later compatible release.

## [0.18.0] - 2026-12-29

### Added

- `nn.packed_causal_attention` takes one document start per token instead of a dense document mask. Each row attends only to its own document, up to and including itself. Devices can opt in to packed `sdpa` and `sdpa_grad`. Other devices run causal attention separately for each document ([#273](https://github.com/briar-systems/smll/issues/273)).

### Changed

- Backward can accumulate fresh bound parameter gradients directly into the model's storage, including inside checkpointed segments. This saves a second copy on the work tape when the gradient precisions match ([#266](https://github.com/briar-systems/smll/issues/266)).
- The demos use smll-be-vulkan 0.19.0.

### Fixed

- Llama sessions recompute a live prefix when the effective product precision changes. Prefix stores and batch pools reject incompatible cached keys and values even when the compute dtype is unchanged ([#270](https://github.com/briar-systems/smll/issues/270)).

## [0.17.0] - 2026-12-26

### Added

- `Operation.dropout` and `kernel.dropout` compute dropout in one command from a 64-bit key, with the Philox4x32-10 generator in `backend.philox`. A device that does not claim the command gets the same mask from the host ([#255](https://github.com/briar-systems/smll/issues/255)).
- `tensor.draw_key` draws a key for a random operation. `start_key_record`, `take_keys`, `start_key_replay` and `end_key_replay` record keys and give them out again ([#255](https://github.com/briar-systems/smll/issues/255)).

### Changed

- `nn.dropout` draws one key for each call and stores no mask. The same seed drops different elements than in 0.16. With smll-be-vulkan 0.17.0 on an RTX 2080 SUPER, a training step of SmolLM2-135M over 4 sequences of 128 tokens with dropout of 0.1 takes 167 ms instead of 388, and with checkpointing 201 instead of 431, the same as without dropout ([#255](https://github.com/briar-systems/smll/issues/255)).

### Fixed

- `autograd.checkpoint` drops the same elements when it computes a block again in the backward pass. It drew a new mask, so gradients were wrong and training with dropout could diverge ([#255](https://github.com/briar-systems/smll/issues/255)).

## [0.16.0] - 2026-12-26

### Added

- `Operation.sdpa_grad` and `kernel.sdpa_grad` compute the gradients of an attention in one command, for any of its queries, keys and values. `kernel.sdpa_saved` also writes the log-sum-exp of each query row, which the gradient reads instead of computing the scores again ([#150](https://github.com/briar-systems/smll/issues/150)).
- `kernel.sdpa_supported` and `kernel.sdpa_grad_supported` say whether a device takes an attention, before anything is allocated ([#150](https://github.com/briar-systems/smll/issues/150)).

### Changed

- Attention that needs a gradient runs as one command each way on a device that takes both. With smll-be-vulkan 0.16.0 on an RTX 2080 SUPER, a training step of SmolLM2-135M over one sequence of 512 tokens takes 169 ms instead of 182 in `single` and about 99 instead of 125 under `autocast` to `half`, and with checkpointing about 222 instead of 265 and 128 instead of 164. Over four sequences of 128 tokens in `single` it takes the same time as before ([#150](https://github.com/briar-systems/smll/issues/150)).
- Under `autocast`, one attention command over 32 or more query rows takes its queries, keys and values in the narrow precision and returns a result in it ([#150](https://github.com/briar-systems/smll/issues/150)).
- `llama.save` packs its range on the device and downloads it once, so `llama_cache.save` waits once for each group of blocks. Saving 1024 tokens of SmolLM2-135M in `single` takes 31 ms instead of 46 on the same GPU ([#256](https://github.com/briar-systems/smll/issues/256)).

## [0.15.0] - 2026-12-26

A training step of SmolLM2-135M with `demo/finetune` at 4 sequences of 128 tokens takes 200 ms instead of 280 on an RTX 2080 SUPER, and 203 instead of 232 with `--keep`.

### Added

- `tensor.scratch` gives the training tape that a tape owns for work inside a pass. Its buffers serve the next use, and `reset`, `place` and `dnit` of the owner reach it ([#249](https://github.com/briar-systems/smll/issues/249)).
- `kernel.contract` sums over batch axes that the destination does not have, where they run on into the inner axis of both operands, and writes a destination stored by columns ([#248](https://github.com/briar-systems/smll/issues/248)).

### Changed

- The gradient of a weight that a batch shares is one product that writes into the gradient. It was a product for each sequence, added up or copied afterwards ([#248](https://github.com/briar-systems/smll/issues/248)).
- Checkpointed blocks share one scratch tape, so a step that repeats allocates nothing and waits for the device once instead of about 60 times. `Tape.allocations` and `Tape.memory` count the scratch tapes too ([#249](https://github.com/briar-systems/smll/issues/249)).
- Buffers that only a forward pass uses stay with the tape for the next step. They were released in the backward pass and allocated again ([#249](https://github.com/briar-systems/smll/issues/249)).
- `llama` computes its rotary angles once a pass with `frugal` too, instead of twice for every block ([#249](https://github.com/briar-systems/smll/issues/249)).

## [0.14.1] - 2026-12-26

### Fixed

- Attention that needs a gradient runs as separate commands again. With the one command of 0.14.0 its backward pass computed the scores a second time and took about three times as long on a GPU, 10.8 ms of a training step of SmolLM2-135M instead of 3.5 on an RTX 2080 SUPER ([#150](https://github.com/briar-systems/smll/issues/150)).

## [0.14.0] - 2026-12-26

SMLL needs Mach 8.24.10 or newer in the 8 series.

### Added

- `Operation.sdpa` and `kernel.sdpa` compute attention in one command, with query heads that share keys and values, a causal offset and an optional bias. Attention in `nn` hands the command to a device that takes it and uses separate products and softmax everywhere else, with the same results as before. `smll-be-vulkan` 0.14.0 takes it for the shapes where it is faster ([#150](https://github.com/briar-systems/smll/issues/150)).
- `Query.sdpa` describes the extents and layout of an attention, so a backend can decline a shape ([#240](https://github.com/briar-systems/smll/issues/240)).
- `Tape.narrow` keeps results in the precision of `autocast` while it is set ([#237](https://github.com/briar-systems/smll/issues/237)).

### Changed

- Products under `autocast` share one narrow copy of an operand until its buffer is written, and the feed-forward block of `llama` stays in the narrow precision ([#237](https://github.com/briar-systems/smll/issues/237)).
- Sums and maxima over many neighbouring columns read the rows in order on the CPU. On one core of a Ryzen 7 5800X3D a sum of 64 rows by 512 runs about 3 times as fast and 256 by 1024 4.5 times ([#235](https://github.com/briar-systems/smll/issues/235)).
- Sums, blends and scatters in `single` use AVX2 on an x86-64 CPU that has it, with results equal to the bit. Scatters run up to 1.38 times as fast ([#226](https://github.com/briar-systems/smll/issues/226)).

## [0.13.0] - 2026-12-25

### Added

- `Batch.decode` of `models.llama_batch` takes a hook, `DecodeAttention`, that attends straight over the pool of blocks, so a step no longer copies the keys and values. `smll_be_vk.paged` in smll-be-vulkan 0.13.0 has one. With it SmolLM2-360M in `half` on an RTX 2080 SUPER draws 963 tokens a second over 32 sequences and 726 over 16, against 622 and 518 without ([#154](https://github.com/briar-systems/smll/issues/154)).
- `Operation.rotate` and `kernel.rotate` turn pairs of elements in one command. A backend that does not claim it gets the three products as before ([#216](https://github.com/briar-systems/smll/issues/216)).

### Changed

- **Breaking:** `ops.rotate` takes one table with the cosines and then the sines along its last axis. `llama.angles` returns that table, `llama.states` takes it, and `Session.turns` and `Batch.turns` take the place of `cosine` and `sine` ([#216](https://github.com/briar-systems/smll/issues/216)).
- Commands on `cpu.HOST` allocate room for a copy only when they need it ([#221](https://github.com/briar-systems/smll/issues/221)).
- `demo/eval` and `demo/vulkan` use and check `smll_be_vk.paged` ([#154](https://github.com/briar-systems/smll/issues/154)).

### Fixed

- The conformance checks allow a convolution with filters of one element the rounding of a matrix product, so `demo/vulkan` passes on a Radeon 8060S again ([#229](https://github.com/briar-systems/smll/issues/229)).

## [0.12.0] - 2026-12-25

### Added

- `models.llama_batch` generates several sequences at once, each at its own length, from one pool of keys and values. Sequences that begin alike share what they have in common. On an RTX 2080 SUPER, SmolLM2-360M in `half` draws 201 tokens a second over 4 sequences and 409 over 16, where one alone draws 77 ([#154](https://github.com/briar-systems/smll/issues/154)).
- `llama.states`, `llama.mix`, `llama.angles` and `llama.score` are the parts of a pass, for callers that keep keys and values their own way through `llama.Memory` ([#154](https://github.com/briar-systems/smll/issues/154)).
- `nn.masked_attention`, and `models.prefix`, a tree of sequences that share their beginnings ([#154](https://github.com/briar-systems/smll/issues/154)).
- `demo/eval --together n` measures several sequences at once ([#154](https://github.com/briar-systems/smll/issues/154)).
- `demo/resnet --profile` prints where a batch spends its time, and `models.resnet` labels its stages.
- `demo/vulkan` checks the large, split and `int4_min` products of packed weights.

### Changed

- Training convolutions on the CPU takes less time. A step of a small convolutional network takes 7.3 ms instead of 9.3 on a Ryzen 7 5800X3D ([#212](https://github.com/briar-systems/smll/issues/212)).
- Elementwise operations in `single` and `double`, maxima, and sums and scatters in `double` use AVX2 on an x86-64 CPU that has it, with results equal to the bit. Those in `double` run 1.2 to 1.8 times as fast ([#133](https://github.com/briar-systems/smll/issues/133)).
- `quant.linear` follows `autocast`, and `demo/eval` takes `--narrow` together with `--pack` ([#213](https://github.com/briar-systems/smll/pull/213)).
- **Breaking:** `llama_cache.Store` keeps its blocks in `tree`, in place of `root`, `oldest` and `newest` ([#154](https://github.com/briar-systems/smll/issues/154)).

## [0.11.0] - 2026-12-25

### Added

- `models.llama` runs Llama 3, Mistral, Qwen2 and Qwen3 models. It takes stretched rotary frequencies, heads with a depth of their own, biases in the attention and normalized queries and keys. Nine small models of these kinds give the scores of Hugging Face `transformers` ([#155](https://github.com/briar-systems/smll/issues/155)).
- `llama_gguf` reads the same models from GGUF files, and `tokenizer_gguf` takes the rules of Qwen. Files of Llama 3.2 1B, Qwen3 0.6B and Qwen2.5 0.5B give the scores of PyTorch ([#155](https://github.com/briar-systems/smll/issues/155)).
- `demo/chat --model Qwen2.5-0.5B` ([#155](https://github.com/briar-systems/smll/issues/155)).
- `tokenizer.append` adds tokens that only `tokenizer.json` lists, and `tokenizer.QWEN2` holds the rules of Qwen ([#155](https://github.com/briar-systems/smll/issues/155)).
- `ops.rotate` turns pairs of features by an angle for each position ([#204](https://github.com/briar-systems/smll/issues/204)).

### Changed

- The CPU shares the attention of a few rows between threads. SmolLM2-135M in `int8` generates 65 to 77 tokens a second on a Ryzen 7 5800X3D instead of 39 to 54 ([#133](https://github.com/briar-systems/smll/issues/133)).
- Products of `int8`, `int4` and `int4_min` weights take less time on an x86-64 CPU with AVX2. SmolLM2-360M in `int8` reads 53 tokens in 136 to 155 ms on the same CPU instead of 172 to 184 ([#202](https://github.com/briar-systems/smll/issues/202)).
- The CPU gathers and scatters whole rows. Looking up 512 rows of 576 takes 0.03 ms instead of 0.80 ([#133](https://github.com/briar-systems/smll/issues/133)).
- `sample.pick` ranks only the scores it can keep. With 49152 scores, temperature 0.2 and top-p 0.9 a choice takes 0.2 ms instead of 1.2, and the probabilities are the same ([#153](https://github.com/briar-systems/smll/issues/153)).
- The rotary positions of `models.llama` take fewer commands on a device. A token of SmolLM2-360M takes 773 instead of 997 ([#204](https://github.com/briar-systems/smll/issues/204)).
- `llama.read` refuses a `config.json` of another `model_type`, which it used to read as a Llama, and attention over a sliding window, as in Mistral 7B v0.1 ([#155](https://github.com/briar-systems/smll/issues/155)).

## [0.10.0] - 2026-12-25

### Added

- `demo/eval --narrow` measures the perplexity and the speed of a model that multiplies in the 16 bits of its weights ([#194](https://github.com/briar-systems/smll/issues/194)).

### Changed

- `optim.step` updates once where it wrote a trial first. It measures the gradients in one read, and with Adam or AdamW in `single` or `double` and no L2 penalty their norm shows that no value can leave the finite range. A step still applies everything or changes nothing. On an RTX 2080 SUPER a step over 60 layers of 512 takes 2.2 ms instead of 2.6 ([#196](https://github.com/briar-systems/smll/issues/196)).
- Clipping by norm adds the squares of the gradients in runs that do not wait for each other. The same step with `optim.Clip.norm` takes 2.3 ms instead of 11.3 ([#193](https://github.com/briar-systems/smll/issues/193)).
- `quant.pack` chooses the scale and min of an `int4_min` block by its squared error and not by its range. Perplexity falls from 41.1 to 38.6 with SmolLM2-135M, from 27.2 to 26.9 with 360M and from 20.8 to 20.3 with 1.7B. Packing takes three to four times as long. A `Q4_K_M` file is still better ([#187](https://github.com/briar-systems/smll/issues/187)).
- `demo/chat --compact` multiplies in 16 bits by default on Vulkan. SmolLM2-1.7B reads 512 tokens in 199 ms instead of 541 and draws 52 tokens a second instead of 27, with its perplexity within 0.1%. `--no-narrow` turns it off ([#194](https://github.com/briar-systems/smll/issues/194)).
- **Breaking:** `smll.backend.cpu.packed.pad_first` is `pad_repeat`, and fills a short block by repeating its weights in turn ([#187](https://github.com/briar-systems/smll/issues/187)).

## [0.9.0] - 2026-12-24

### Added

- `quant.Format.int4_min` packs weights in four bits with a scale and a min for each 32, in the 20 bytes that `int4` takes. Against the dense model, perplexity rises by 13.0% instead of 16.5% with SmolLM2-360M. `backend.Contraction.q4_min` multiplies by it, on the CPU and with smll-be-vulkan 0.9.0 ([#152](https://github.com/briar-systems/smll/issues/152)).
- `quant.supports` says whether a device multiplies by a packed format. `quant.blank` and `quant.pack` refuse a format the device does not support ([#152](https://github.com/briar-systems/smll/issues/152)).
- `smll.backend.profile` adds the samples of a profile up into a row for each label and operation. `backend.profile_current` reads the current label, and `models.llama` labels the parts of a block. `demo/chat` prints where a prompt and a token spend their time with `--profile` ([#146](https://github.com/briar-systems/smll/issues/146)).
- `backend.conformance` checks packed products of one row, the path of every generated token.

### Changed

- **Breaking:** `llama_gguf.build_packed_gguf` and `gguf.packed_format` keep `Q4_K` and `Q4_1` tensors in four bits, in 20 bytes for 32 weights instead of 36. A SmolLM2-1.7B file in `Q4_K_M` takes 1272 MiB, and its perplexity is 2.8% above the dense model. `build_packed_gguf` still takes `int8` on a device without `q4_min` ([#152](https://github.com/briar-systems/smll/issues/152)).
- **Breaking:** `evaluate`, `dot` and `encode` of `smll.backend.cpu.packed` take the `backend.Contraction` in place of `four` ([#152](https://github.com/briar-systems/smll/issues/152)).

## [0.8.0] - 2026-12-24

### Added

- A device can time its work. `backend.profile_start` takes an array of samples, `backend.profile_label` names what is submitted from there on, and `backend.profile_stop` fills in when each command and transfer started and how long it took. smll-be-vulkan 0.8.0 supports it, and `demo/vulkan` prints where a training step spends its time ([#149](https://github.com/briar-systems/smll/issues/149)).
- `backend.operation_name` gives the name of an operation ([#149](https://github.com/briar-systems/smll/issues/149)).
- `backend.conformance` checks that a download sees what queued commands write ([#181](https://github.com/briar-systems/smll/issues/181)).

### Changed

- Reading a tensor from a device waits for it once instead of twice. On an RTX 2080 SUPER a training step of the small network in `demo/vulkan` takes 0.27 ms instead of 0.33. A backend has to order a download after the commands submitted before it, as `backend.Device` always said, since `backend.transfer` no longer synchronizes first ([#181](https://github.com/briar-systems/smll/issues/181)).

## [0.7.0] - 2026-12-24

### Added

- `sample.Settings.min_p` drops the indices less likely than a share of the best one, and `sample.penalize` lowers the scores of what was already chosen by a repetition, frequency and presence penalty ([#160](https://github.com/briar-systems/smll/issues/160)).
- `nn.cache` keeps the keys and values of an attention by position, for any decoder that writes one token at a time ([#125](https://github.com/briar-systems/smll/issues/125)).
- Custom kernels. `kernel.custom` runs a kernel that you write for a backend over whole tensors, in order with the built-in commands and without a manual sync. The backend compiles it to a `backend.Kernel`, which `backend.release_kernel` releases. smll-be-vulkan 0.7.0 compiles SPIR-V, and `demo/vulkan` has an example ([#147](https://github.com/briar-systems/smll/issues/147)).
- `int8` and `uint8` store one byte per element. They can be filled, copied, converted and gathered on the CPU, and read from and written to safetensors and SMLL files. They hold no gradients and do no arithmetic ([#148](https://github.com/briar-systems/smll/issues/148)).
- `backend.conformance` checks that a device computes what `smll.backend` says, so a new backend needs no such tests of its own ([#11](https://github.com/briar-systems/smll/issues/11)).
- `backend.attach` and `backend.detach` count what still uses a device, and `backend.close` refuses while anything does ([#124](https://github.com/briar-systems/smll/issues/124)).

### Changed

- `whisper.transcribe` keeps the keys and values of the tokens it has written, so each token costs one position instead of all of them. With Whisper tiny, 60 seconds of speech take 0.84 s instead of 1.65 on an RTX 2080 SUPER and 2.0 s instead of 3.7 on a Ryzen 7 5800X3D ([#125](https://github.com/briar-systems/smll/issues/125)).
- Cross entropy, RMS and layer normalization fall back to basic operations on a device that has no kernel for them, or none for the precisions at hand ([#124](https://github.com/briar-systems/smll/issues/124)).
- **Breaking:** `backend.Device.supports` takes a `backend.Query`, which names the operation and the precision of every operand, and `biases` is gone. Ask through `backend.supports(device, ?query)` ([#124](https://github.com/briar-systems/smll/issues/124)).
- **Breaking:** `backend.Command` holds its operation and the settings of it in one tag, `kind`. A backend reads `c.kind`, and `backend.operation(?c.kind)` gives the operation alone ([#124](https://github.com/briar-systems/smll/issues/124)).

  | Old | New |
  | --- | --- |
  | `Command.op`, `epsilon`, `unary`, `binary`, `window`, `shape`, `softmax`, `adam` | `Command.kind` |
  | `backend.command(op: Operation)` | `backend.command(kind: Kind)` |
  | `backend.tap(c, r, k)` | `backend.tap(c, w, r, k)` |
  | `backend.rowwise`, `backend.packed` | removed |
  | `kernel.pointwise(op, y, a, b, alpha, beta, unary, binary)` | `kernel.pointwise(op, y, a, b, alpha, beta)` with a `backend.Pointwise`, `kernel.unary` and `kernel.binary` |
  | `kernel.reduce` with a `backend.Operation` | `kernel.reduce` with a `backend.Reduction` |
  | `kernel.convolve` and `kernel.biased_convolve` with a `backend.Operation` | the same with a `backend.ConvolveTarget` |

- **Breaking:** `backend.Buffer` loses `next` and `pass`, which only the tape used ([#124](https://github.com/briar-systems/smll/issues/124)).
- **Breaking:** `backend.DType` has the cases `int8` and `uint8`, and `backend.Operation` and `backend.Kind` have `custom`. A backend has to refuse what it does not run ([#148](https://github.com/briar-systems/smll/issues/148)), ([#147](https://github.com/briar-systems/smll/issues/147)).
- **Breaking:** `llama.Session.keys` and `values` are now `held.keys` and `held.values`, in the shared `nn.cache.Cache` ([#125](https://github.com/briar-systems/smll/issues/125)).
- **Breaking:** reorganized ecosystem modules into layered directories (`nn/`, `data/`, `format/`, `text/`), changing only module paths and imports ([#132](https://github.com/briar-systems/smll/issues/132)).

  | Old module | New module |
  | --- | --- |
  | `smll.vision` | `smll.nn.vision` |
  | `smll.sample` | `smll.nn.sample` |
  | `smll.audio` | `smll.data.audio` |
  | `smll.loader` | `smll.data.loader` |
  | `smll.transform` | `smll.data.transform` |
  | `smll.idx` | `smll.data.idx` |
  | `smll.io` | `smll.format.io` |
  | `smll.payload` | `smll.format.payload` |
  | `smll.safetensors` | `smll.format.safetensors` |
  | `smll.gguf` | `smll.format.gguf` |
  | `smll.tokenizer` | `smll.text.tokenizer` |
  | `smll.tokenizer.unicode` | `smll.text.unicode` |
  | `smll.tokenizer.meta` | `smll.text.tokenizer_meta` |
  | `smll.tokenizer.gguf` | `smll.text.tokenizer_gguf` |
  | `smll.sentencepiece` | `smll.text.sentencepiece` |
  | `smll.sentencepiece.gguf` | `smll.text.sentencepiece_gguf` |
  | `smll.wordpiece` | `smll.text.wordpiece` |

## [0.6.0] - 2026-12-23

### Added

- `payload.verify_payload_representable` tells a payload that cannot be read from one that holds a value the destination cannot, as a `payload.Check`. A GGUF file that fails to read now reports `Error.io` instead of `Error.nonfinite` ([#142](https://github.com/briar-systems/smll/issues/142)).
- `ops.gradient_type` is public and says in which precision the gradient of a tensor is kept ([#126](https://github.com/briar-systems/smll/issues/126)).

### Changed

- `ops.erf`, `ops.gelu_erf` and their gradients are computed to `double` precision on a `double` tape on the CPU, where they were right to about seven digits. The narrower precisions and GPUs keep the fast approximation ([#70](https://github.com/briar-systems/smll/issues/70)).
- Layer normalization, group normalization and the pooling of `bert.pool` add up in `single` when the tape computes in `half` or `bfloat`, so that squares no longer overflow ([#138](https://github.com/briar-systems/smll/issues/138)), ([#140](https://github.com/briar-systems/smll/issues/140)).
- A model built with deferred weights no longer fills the weights of its normalization and LSTM layers, or the position codes of Whisper, before they are loaded ([#138](https://github.com/briar-systems/smll/issues/138)), ([#140](https://github.com/briar-systems/smll/issues/140)).
- An opened CPU device reserves scratch only for the threads that started ([#129](https://github.com/briar-systems/smll/issues/129)).
- `sentencepiece.set_scores` refuses scores that are not finite, `tokenizer.save` refuses a vocabulary that holds the same token twice, and `wordpiece.load` refuses anything but a regular file of at most 256 MiB ([#144](https://github.com/briar-systems/smll/issues/144)).
- `backend.submit` refuses a command that contracts or reduces over an empty axis, and `autograd.backward_scaled` a scale that the precision of the loss's gradient cannot hold ([#129](https://github.com/briar-systems/smll/issues/129)), ([#126](https://github.com/briar-systems/smll/issues/126)).

### Fixed

- Tapes on different threads may use the default CPU device at the same time. They shared one packing buffer, which could give wrong products, and counted memory without synchronization ([#127](https://github.com/briar-systems/smll/issues/127)).
- `tensor.assign` of a tensor onto a view of itself, such as its transpose, no longer reads elements it has already written ([#126](https://github.com/briar-systems/smll/issues/126)).
- A failed synchronization no longer loses the spare storage of a tape, `tensor.rewind` keeps the order of storage and refuses to go back past an open lease, and destroying a zeroed tape does nothing ([#126](https://github.com/briar-systems/smll/issues/126)).
- `ops.softplus` no longer overflows in `half`, and `ops.clamp` gives no `NaN` for infinite inputs or bounds ([#126](https://github.com/briar-systems/smll/issues/126)).
- `autograd.checkpoint` keeps parameter gradients in the precision they have without it, and `autograd.hessian_vector` treats a tracked direction as constant ([#126](https://github.com/briar-systems/smll/issues/126)).
- A step with zero gradients and a tiny clipping norm no longer divides zero by zero, and a learning rate that is negative or not finite fails the step ([#126](https://github.com/briar-systems/smll/issues/126)).
- `tokenizer.from_tokens` no longer corrupts tokens whose bytes overlap or come out of order ([#144](https://github.com/briar-systems/smll/issues/144)).
- `llama.adapt` leaves the model as it was when it fails part of the way ([#140](https://github.com/briar-systems/smll/issues/140)).
- `whisper.transcribe` refuses a prefix as long as the model's positions, and `whisper.likeliest` no longer picks a score that is `NaN` over a finite one ([#140](https://github.com/briar-systems/smll/issues/140)).
- Reading 24-bit WAV samples no longer reads a byte past the last one, and attention over a tensor of the highest rank no longer writes past an array ([#138](https://github.com/briar-systems/smll/issues/138)).
- Files over 2 GiB can be read on macOS ([#142](https://github.com/briar-systems/smll/issues/142)).
- Arguments that are nil, empty or too large are refused instead of read in `tensor`, `kernel`, `nn`, `data`, `transform`, `audio`, `quant`, `payload`, the models and the tokenizers ([#126](https://github.com/briar-systems/smll/issues/126)), ([#138](https://github.com/briar-systems/smll/issues/138)), ([#140](https://github.com/briar-systems/smll/issues/140)), ([#142](https://github.com/briar-systems/smll/issues/142)), ([#144](https://github.com/briar-systems/smll/issues/144)).

## [0.5.0] - 2026-12-23

### Added

- `sentencepiece.from_tokens`, `set_scores`, `add_merge` and `set_unk` build a SentencePiece tokenizer without a file ([#46](https://github.com/briar-systems/smll/issues/46)).

### Changed

- **Breaking:** SMLL needs Mach 8.24.0, which fixes wrong code in optimized builds, and moves to mach-std 11, mach-math 0.3 and mach-json 0.5. A project that depends on them moves with it. `payload.read_exact_at`, `payload.file_payload`, `gguf.File` and `idx.Source` take or hold an open file as `std.io.stream.File`, where std had `std.filesystem.File`.
- **Breaking:** `sentencepiece.load_gguf` is now `load` in `smll.sentencepiece.gguf`, and `sentencepiece.Specials` is `smll.tokenizer.meta.Specials`, the one record that both tokenizer loaders fill ([#46](https://github.com/briar-systems/smll/issues/46)).

## [0.4.0] - 2026-12-22

### Added

- `T.rewind` works on a training tape. It says that nothing made since the mark is read again except the tensors kept, and hands back at once what no backward rule reads, and the rest as soon as backward has read it. The bundled models do this after every block, ResNet after its stem and `autograd.checkpoint` for its segments. The peak of a LoRA step of SmolLM2-135M falls from 1906 to 1241 MiB, and from 1560 to 799 MiB with `bfloat` weights and autocast. That of a ResNet-18 step over 16 images falls from 1180 to 593 MiB. Gradients keep their bits ([#103](https://github.com/briar-systems/smll/issues/103)).
- `T.record_reading`, `T.also_reads` and `ops.attach_reading`, with which a backward rule states whose values it reads. A rule attached with `T.record` or `ops.attach` keeps everything made before it ([#103](https://github.com/briar-systems/smll/issues/103)).
- `ops.give`, which adds a contribution to a gradient and gives its storage away, so that the first one can become the gradient without a copy. `T.lend` hands an older tensor to an open lease, and `T.persist` returns whether the lease would have handed the storage back ([#78](https://github.com/briar-systems/smll/issues/78)).
- `T.Error.released`, the failure of reading a tensor whose storage went back to its tape through `T.rewind`, `T.reclaim` or `T.drop`. Such a tensor kept showing whatever the next owner of the storage wrote before ([#103](https://github.com/briar-systems/smll/issues/103)).
- Commands may carry up to three extra outputs in `backend.Command.more`, fixed per operation by `backend.extra_outputs`, and `backend.Operation.adam` updates parameters and both moments in one pass or checks them without writing tensors against a sticky `int32` flag in `more[2]`, parameterized by `backend.Adam`. `kernel.adam` submits it over dense tensors. A backend without the operation keeps working unchanged ([#49](https://github.com/briar-systems/smll/issues/49)).

### Changed

- **Breaking:** the models give up the intermediates of a block on a training tape, so a tensor saved from inside a block can no longer be read after it. `T.Tape.buffers` is now `T.Tape.stores`, a list of `T.Storage`, and `T.Mark.buffers` is `T.Mark.newest` ([#103](https://github.com/briar-systems/smll/issues/103)).
- Backward no longer reads the input of `ops.relu` or of a batch normalization over its own statistics, so both can be given up. Second derivatives through such a normalization come from the centred values and may differ in their last bits ([#103](https://github.com/briar-systems/smll/issues/103)).
- A step with `opt.clip` set measures the norm of the gradients in one pass over each instead of six, and leaves gradients within the limit as they are. The optimizer's part of a step of SmolLM2-135M takes 508 ms instead of 723 on the CPU and 85 ms instead of 106 on an RTX 2080 SUPER ([#49](https://github.com/briar-systems/smll/issues/49)).
- `optim.step` runs Adam and AdamW through `kernel.adam` on the CPU and skips allocating the unused proposal and gradient scratch buffers. On SmolLM2-135M in `single` on a Ryzen AI MAX+ 395, optimizer peak memory drops from 1,566 MiB to 1,134 MiB, the optimizer's part of a step drops from 537.5 ms to 53.8 ms unclipped and from 522.9 ms to 74.9 ms with `opt.clip` set, and total step time drops from 718.6 ms to 215.8 ms and from 686.2 ms to 249.0 ms ([#49](https://github.com/briar-systems/smll/issues/49)).
- The backward rule of `nn.cross_entropy` writes into the gradient of the logits a few rows at a time, where it held two more buffers of their size. The peak of a checkpointed LoRA step of SmolLM2-135M falls from 940 to 780 MiB, and from 588 to 428 MiB with `bfloat` weights and autocast. Gradients keep their bits ([#106](https://github.com/briar-systems/smll/issues/106)).
- Backward takes over the storage of a contribution that its rule gives away instead of copying it. A ResNet-18 step over 16 images copies 240 MiB instead of 586 and takes 61.7 ms instead of 64.1 on an RTX 2080 SUPER, and a step over all weights of SmolLM2-135M copies 2034 MiB instead of 2745 and takes 269 ms instead of 282. Gradients keep their bits ([#78](https://github.com/briar-systems/smll/issues/78)).
- The CPU copies `half` and `bfloat` elements into `single` ones in vector lanes at any scale and blend, as when a gradient of 16 bits is added to one in `single`. That sum takes 0.4 ms instead of 14 over 2.4 million elements on 4 threads ([#77](https://github.com/briar-systems/smll/issues/77)).

### Fixed

- A product of one long row and one long column on the CPU adds up in `double`. Over 28 million equal elements in `single` it came out 0.7 percent low ([#49](https://github.com/briar-systems/smll/issues/49)).

## [0.3.0] - 2026-12-22

### Added

- GGUF tensors stored as `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K` and `Q6_K` load, so the common `Q4_K_M` and `Q5_K_M` files do. Packed loading stores them as `int8`, which takes SmolLM2-135M from 538 to 233 MB ([#40](https://github.com/briar-systems/smll/issues/40)).
- Commands may carry a bias, one more operand that joins the result of the operation before `alpha`, on devices whose new `backend.Device.biases` accepts it. A backend that does not set it keeps working unchanged and never receives one ([#75](https://github.com/briar-systems/smll/issues/75)).
- `vision.biased_conv2d` and `vision.biased_conv_transpose2d`, which add a bias to every output channel, and `kernel.biased_convolve` below them ([#75](https://github.com/briar-systems/smll/issues/75)).
- `llama.save`, `llama.restore` and `llama.state_bytes`, which copy a session's keys, values and token ids for a range of positions to host memory and back in one transfer per layer. `llama_cache.Store` keeps many conversations that way, in blocks of 16 tokens up to a byte limit, and what they begin with only once ([#85](https://github.com/briar-systems/smll/issues/85)).

### Changed

- `llama.feed` compares a sequence with the tokens the session holds and reuses their shared prefix. A sequence may differ from the last one anywhere, or be shorter, where one that changed earlier tokens gave wrong scores before ([#84](https://github.com/briar-systems/smll/issues/84)).
- Loading checks weights for infinities and NaN by their exponents alone, where the destination holds every finite value of the source. A checked load of SmolLM2-135M from `bfloat` into `single` takes about 0.1 s instead of 0.8 s ([#39](https://github.com/briar-systems/smll/issues/39)).
- Convolution layers add their bias in the pass that computes the convolution, where the device can. The CPU can. A folded ResNet-18 over 16 images in `half` takes 230 ms instead of 240 on 4 CPU threads, and single layers take up to 39% less. Training holds one image less for each convolution with a bias. Under autocast the output of such a layer now rounds once and keeps the narrow type, as one without a bias does ([#75](https://github.com/briar-systems/smll/issues/75)).
- On x86-64 processors with AVX2, FMA and F16C the CPU converts between `half` and `single` with F16C instead of integer operations. Widening 1M elements takes half the time, rounding them a ninth and adding two vectors in `half` a third. Results keep their bits, except that a signalling NaN in `half` widens to a quiet one, as the scalar path always had it ([#95](https://github.com/briar-systems/smll/issues/95)).
- SMLL needs Mach 8.22.0 and mach-std 10.23.0 ([#95](https://github.com/briar-systems/smll/issues/95)).

### Fixed

- Training in `half` through `nn.rescale` and layer normalization learned nothing where inputs passed 256, as the gradient overflowed to zero. It is computed in `single` now ([#90](https://github.com/briar-systems/smll/issues/90)).

## [0.2.0] - 2026-12-22

Faster on the CPU, with device commands that let a GPU do the same work in fewer passes. GGUF files load with their tokenizer and straight into packed weights. The Vulkan backend needs version 0.2.0 to go with it.

### Added

- Tokenizers from GGUF files: `smll.tokenizer.gguf` reads GPT-2, SmolLM and Llama 3 vocabularies, and `smll.sentencepiece` those of Llama models before them ([#41](https://github.com/briar-systems/smll/issues/41)).
- `llama.build_packed`, which `llama_gguf.load_gguf` fills from a GGUF file without holding dense weights. `Q4_0` into `int4` and `Q8_0` into `int8` are exact. Peak device memory for SmolLM2-135M falls from 717 to 179 MB ([#53](https://github.com/briar-systems/smll/issues/53)).
- `llama_gguf.build_packed_gguf`, which takes the packed format of each projection from the type of its tensor, and `llama.build_packed_with`, which asks a callback. On the `Q4_0` file of SmolLM2-135M-Instruct, which stores three weights as `Q4_1`, the score error falls from 0.47 to 0.04 ([#55](https://github.com/briar-systems/smll/issues/55)).
- Device commands for a whole convolution and both of its gradients, with a CPU kernel that reads the image where it lies. A device without them still multiplies a matrix of patches ([#48](https://github.com/briar-systems/smll/issues/48)). The Vulkan backend has them from [smll-be-vulkan#13](https://github.com/briar-systems/smll-be-vulkan/pull/13).
- `ops.affine` and the device command behind it, which scale and shift a tensor by broadcast factors and terms in one pass. A device without the command multiplies and then adds ([#56](https://github.com/briar-systems/smll/issues/56)).
- The device commands `softmax` and `softmax_grad`, which normalize whole rows of scores with a scale, a bias and a causal limit, and compute their gradient. A device without them computes softmax as before ([#50](https://github.com/briar-systems/smll/issues/50)).
- The device commands `pool_max` and `pool_max_grad`, which take the greatest pixel of every window of an image where it lies, and its gradient. A device without them still copies every window ([#65](https://github.com/briar-systems/smll/issues/65)).
- `nn.fold_conv2d`, `nn.fold_conv1d` and `nn.fold_conv_transpose2d`, which move a batch normalization into the convolution before it for inference, and `resnet.fold`, which does so for a whole network. A ResNet-18 pass over 16 images takes 202 ms on 4 CPU threads instead of 211 and 15.3 ms on an RTX 2080 SUPER instead of 15.9 in `single`. A folded layer fails to train ([#64](https://github.com/briar-systems/smll/issues/64)).

### Changed

- A Llama session reads a long prompt in chunks of 512 tokens, so its working memory no longer grows with the prompt. Token ids outside the vocabulary are refused. A prompt of 2,000 tokens took 15 to 20% longer on Vulkan when this was measured ([#51](https://github.com/briar-systems/smll/issues/51)).
- Batch normalization by the statistics of the batch reads its input in the order it is stored and computes its gradient in closed form, in 8 passes over the image instead of 32. A ResNet-18 training step over 16 images takes 56 ms instead of 97 on an RTX 2080 SUPER and 855 ms instead of 1203 on 4 CPU threads, and holds 1.10 GB instead of 1.88. Second derivatives still work. Results can differ from earlier versions by rounding ([#62](https://github.com/briar-systems/smll/issues/62)).
- Products whose outputs share no row or column, such as the dot products of matching rows, sums of 16-bit elements into binary32, and scales and shifts of short rows run through vector kernels on the CPU ([#62](https://github.com/briar-systems/smll/issues/62)).
- Convolutions add their bias in place where no gradient is recorded, which holds one image less in memory.
- Mach 8.20.3 or newer in the 8 series is required, because earlier compilers can use wrong values in optimized x86-64 builds ([mirl#1456](https://github.com/briar-systems/mirl/issues/1456)).
- CPU products, convolutions and elementwise work on `half` and `bfloat` storage run through the vector kernels, which makes large products and convolutions tens of times faster. Products and convolutions with 16-bit outputs sum in binary32 and round once, so a result can differ from earlier versions by about one unit in the last place ([#14](https://github.com/briar-systems/smll/issues/14)).
- Batch normalization by running statistics scales and shifts its input in one pass and returns a dense tensor, which takes a fifth to a quarter off a ResNet-18 pass on the CPU. Results can differ from earlier versions by rounding ([#56](https://github.com/briar-systems/smll/issues/56)).
- Casts between `single` and 16-bit storage run in vector lanes on the CPU, many times faster than before.
- `nn.softmax`, attention and sparse cross-entropy compute whole rows of probabilities in vector lanes on the CPU. A 512-token prompt of SmolLM2-135M takes about a third less time on 16 threads. Results can differ from earlier versions by rounding ([#50](https://github.com/briar-systems/smll/issues/50)).
- The exponential, activations, their gradients and RMS and layer normalization run in vector lanes on the CPU, eight to twenty times faster in `single`. A 512-token prompt of SmolLM2-135M takes a fifth fewer cycles. Results can differ from earlier versions by a few units in the last place ([#68](https://github.com/briar-systems/smll/issues/68)).
- `vision.max_pool2d` and `vision.avg_pool2d` no longer copy every window. An average is now a convolution with one repeated tap, on any device with the convolution commands. On one CPU thread the maximum of ResNet-18 takes a quarter of the time in `single` and a tenth in `bfloat`, and a ResNet-18 pass takes 214 ms on 4 threads instead of 237. Averages and gradients can differ from earlier versions by rounding ([#65](https://github.com/briar-systems/smll/issues/65)).

### Fixed

- Batch normalization of `half` tensors sums in binary32, so a feature of many elements no longer turns its running statistics infinite ([#62](https://github.com/briar-systems/smll/issues/62)).
- `T.assign` counts as a write of its tensor like every other one, so an optimizer holding a wider copy of a 16-bit parameter takes the new values instead of overwriting them.

## [0.1.0] - 2026-12-21

The first release. It needs Mach 8.20.2 or newer in the 8 series, because earlier compilers can miscompile optimized builds ([mach#5492](https://github.com/briar-systems/mach/issues/5492)).

### Added

- Tensors in binary64, binary32, binary16 and bfloat16 with zero-copy views, and reverse-mode differentiation with gradient checkpointing and Hessian-vector products.
- Linear, embedding, convolution, normalization, attention, LSTM, GRU and LoRA layers, and the usual regression and classification losses.
- SGD, momentum, Adam, AdamW and RMSprop with parameter groups, learning rate schedules, gradient clipping and loss scaling.
- A CPU device that spreads work over threads, with AVX2 and FMA kernels chosen at run time, and an interface for other devices. The Vulkan backend is a package of its own, [smll-be-vulkan](https://github.com/briar-systems/smll-be-vulkan).
- Llama, BERT, ResNet and Whisper models that load published weights.
- Weights from safetensors files, whole or sharded, and Llama models from GGUF files stored as F32, F16, BF16, Q8_0, Q4_0 or Q4_1. Training checkpoints that restore the optimizer.
- INT8 and INT4 weights for inference, for single layers and whole Llama models.
- Byte-level BPE and WordPiece tokenizers, and sampling by temperature, top-k and top-p.
- Datasets, transforms and a threaded batch loader, with readers for IDX and WAV files.

