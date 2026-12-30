# Devices and performance

[SMLL](../README.md) · [API reference](smll/README.md)

## Devices

CPU execution is built in. The shared `cpu.HOST` device runs every command on the calling thread. `cpu.driver()` opens a CPU device that owns one worker per hardware thread, and `cpu.configured(?config)` chooses the count through `cpu.Config`. Opened devices split large commands over disjoint ranges of their output, so every result is bitwise identical to `cpu.HOST`, and host callbacks may run on several threads at once. Single and double precision products pack their operands into cache-blocked panels for register-tiled kernels, with AVX2 and FMA selected at run time on x86-64. `half` and `bfloat` operands are widened to binary32 while they are packed, never as a whole copy. `half` converts with F16C on processors that have it beside AVX2 and FMA, and with integer operations on any other, to the same bits except that F16C widens a signalling NaN to a quiet one. Every output sums its contraction in fixed blocks, so products also match across thread counts. A product with fewer than four rows or columns, such as one token through a layer, skips the packing and reads its operands in place. Convolutions and both of their gradients run through the same register tiles, reading the image where it lies and packing only the strip of it a tile needs, and a depthwise convolution of `single` or `double` reads both operands in place. The image gradient of a `single` filter that stays within the image at stride one adds the products of each tap straight into the image, where the filter fits the scratch memory of one thread. Pooling and its gradients slide their windows over the rows of each channel in vector lanes, in every real precision, and small channels share their loops. Products and convolutions that write 16-bit storage hold their sums in binary32 until the contraction ends and round each output once. Fills, copies, rectifiers, arithmetic, sums and maxima over contiguous rows of any real precision run in vector lanes that reproduce the scalar reference bit for bit, and so do copies between `single` and 16-bit storage. The affine command, which scales and shifts by a pair for each row or element, and the rotate command, which turns pairs of elements by cosines and sines, compute in binary32 for outputs up to that precision. So do the exponential, the activations and their gradients, and over rows of eight elements or more RMS and layer normalization, softmax, its gradient and sparse cross-entropy. On Linux a program that links a C library is loader-hosted and starts no std threads until it installs a host-thread backend, as `demo/mnist` does with `mach-posix-threads`. Without one the device runs every command on the calling thread and `cpu.threads` reports one. Applications choose any number of devices explicitly. The [device interface](smll/backend.md) is shared by the [CPU implementation](../src/backend/cpu.mach) and the [Vulkan backend](https://github.com/briar-systems/smll-be-vulkan). The latter is a separate package, so only its consumers pull Vulkan bindings and compile shaders.

1. Get a driver and call `driver.enumerate(driver.context)`. Open an adapter with `driver.open(driver.context, index, ?device)`. Keep the resulting device at a stable address.
2. Call `T.place(?t, ?device)` before allocating on a tape, and `nn.place(?model, ?device, dtype)` before registering parameters. The default is the shared CPU device. Reset preserves placement.
3. Check `backend.supports(device, ?query)` with a `backend.Query` naming the exact operation and every operand precision you need (`none` means the command carries no buffer in that slot). A rejected kernel records a backend error. Submissions and uploads queue in order and may complete asynchronously. Downloads, host reads and buffer releases wait for the work they depend on. Call `backend.sync(?device)` to wait explicitly.
4. Use `T.transfer(?dst, x, tracked)` to copy logical elements across tapes or devices. Copies within one device stay on that device, including transposed views and precision changes. The copy uses the destination precision and starts a new leaf, so gradients do not cross this boundary. Shared views and parameter bindings stay on their original device.
5. Attach every caller that holds a closable device with `backend.attach(?device)` and pair it with `backend.detach(?device)` (done automatically by `T.place` and `T.dnit`). Release all attachments before calling `backend.close(?device)`. Closing a device with live attachments fails. Serialize calls to each device.

### Vulkan

The [Vulkan backend](https://github.com/briar-systems/smll-be-vulkan) is a package that a project [adds beside SMLL](install.md#vulkan). It requires Vulkan 1.1 and stores `single`, `half`, `bfloat` and `int32` tensors. Its README describes how it queues work, manages memory and computes each kind of command.

```sh
mach dep pull demo/vulkan
mach build demo/vulkan
mach run demo/vulkan
```

[The demo](../demo/vulkan/src/main.mach) runs the [shared checks for backends](#check-a-backend) with cases for the sizes at which its kernels change, then checks hazard ordering, gradients, host callbacks and a full AdamW training run against the host device. `mach run demo/vulkan --profile release -- bench` times products, small commands and a training step, and prints a GPU profile of a training step.

### Other backends

To add another backend, implement `backend.Driver` and populate the callbacks on `backend.Device`. A command computes `y = alpha * op(a, b) + beta * y` over a rank-four output space of strided views, as [the reference device](../src/backend/cpu.mach) shows for every operation. Its `kind` field is a [`backend.Kind`](smll/backend.md) tagged union whose 23 families hold every operation-specific payload by value (pointers inside `backend.Custom` are transient to `dispatch`); call `backend.operation(?c.kind)` when a `backend.Operation` tag is needed for capability matching or reporting. The three convolution commands are the exception to the common space: a [`backend.Convolution`](smll/backend.md) names the extents, strides, gaps and border of an image, a filter bank and an output, and each command computes one of the three from the other two. The two pooling commands, `pool_max` and `pool_max_grad`, lay the windows of the same record over an image without a filter. An average needs no command of its own: it is a convolution of single channels whose filter repeats one stored tap through strides of zero, so a backend must accept such an operand. SMLL checks shapes, bounds and overlap before it submits, so a backend validates nothing. A backend whose `supports` refuses the convolution operations still convolves, through copies of every patch and a product, and one without the pooling commands copies every window before it takes the maximum. One without the affine command multiplies and then adds. One without the rotate command slices the angle table into its halves and multiplies and adds. `backend.Device.supports` receives a `*backend.Query` describing one exact command — its operation and every operand slot's precision, with `none` meaning no buffer in that slot — and is called only through `backend.supports`, which validates operand slots and fixed index precisions first; the device may not keep the pointer to the query after returning. Whether a `conv_output` or `conv_image` command may carry a bias (a third operand that joins the result before `alpha`) is answered by the same callback with `bias` set: if it refuses, `backend.submit` rejects the command, and SMLL adds the bias of a convolution in a command of its own. One without `softmax` and `softmax_grad` computes probabilities from maxima, sums and exponentials, and attention over long histories a tile of keys at a time. One without `entropy` and `entropy_grad` computes cross-entropy from `log_softmax` and `nll`, and one without `rms` or `layer` computes the normalization from sums, square roots and elementwise arithmetic in at least `single` precision. Each allocation belongs to a tape, which recycles it across resets, clearing it with a `fill` command unless the next result overwrites it whole, and releases it once it goes a whole pass unused or the tape is destroyed. Draw buffer metadata from the allocator passed to `allocate` and return it in `release`. `backend.Device.dispatch` may not retain any pointer into the `Command` (including into its family payload) after returning; copy any command metadata needed after dispatch. Order uploads after earlier commands, order downloads after submitted commands so a download returns once its bytes are in host memory (returning zero if the device has failed), and complete all queued work before returning from synchronization. The application imports the implementation alongside SMLL. A backend whose queue supports device timestamps may populate `backend.Device.profiler` with the optional [`backend.Profiler`](smll/backend.md) hooks described under [Profiling device kernels](#profiling-device-kernels).

Byte types (`int8` and `uint8`) are for storage: a backend moves and converts them (`fill`, `copy`, and `gather`), and arithmetic happens in a wider type. Floating-point to integer conversion truncates toward zero, clamps to the destination range (for example, `300` becomes `255` and `-1` becomes `0` in `uint8`), and stores `NaN` as `0` on every target; callers that want rounding must round first.

`argmax` and `topk` select row-wise `(value, index)` pairs along `0..inner` of `a`, writing winning values to `y` (real) and winning indices to `more[0]` (`int32`), ignoring `alpha`, `beta`, `b`, and `bias`. Both require `inner` in `1..=0x80000000`, and `topk` additionally requires `a.strides[3] == 0` and `k = dims[3]` in `1..=inner`, setting `Query.topk` to `k` (`1..=0x80000000`); `argmax` and every other operation leave `Query.topk` at `0`. Ranking follows the associative strict total order `before(va, ia, vb, ib)` so parallel reductions produce the same result: non-NaN precedes NaN, higher numeric value precedes lower, and equal numeric values (including `-0.0 == +0.0` and `+/-inf`) or two NaNs prefer the lower index — so `[NaN, -inf]` returns `(1, -inf)` and an all-NaN row returns index `0`. Callers probe `backend.supports` with the exact operand precisions and `Query.topk`, falling back to the host when unsupported or past a backend's `k` cap.

### Packed causal attention

For independent documents of lengths 2, 1 and 3 in one sequence, pass `[0, 0, 2, 3, 3, 3]` to [`nn.packed_causal_attention`](smll/nn.md). Row 4 can read keys 3 and 4. Each batch item starts again at zero. Pass one start per row in batch order, shared by all query and key/value heads. Each start must repeat the previous one or equal the row number. SMLL checks and copies these values, so the caller can reuse the array immediately.

A driver sets `Device.packed_sdpa` only if it understands `Query.sdpa.starts`. When the field is `some(int32)`, the driver decides whether to accept `sdpa` and `sdpa_grad` separately. Training needs both. The kernels receive the same read-only `Sdpa.starts` view in both directions. Index it in elements as `offset + batch * strides[0] + query_head * strides[1] + row`. The head stride is normally zero, but can be nonzero when independent sequences occupy that axis. Use the query head before dividing by `group`. Exclude earlier documents from the normalization, the saved log-sum-exp and all three gradients. There is no additive bias.

Callers of the lower-level [kernel API](smll/kernel.md) supply a validated, dense, untracked `int32` tensor of shape `[batch, 1..., rows, 1]` and keep it unchanged through backward. Submission checks the layout, device, allocation bounds and output aliases without reading the values back. The training API uploads starts only after a successful probe. Otherwise it runs ordinary causal attention separately for each document, without a sequence-wide document mask.

### Custom kernels

A backend may accept caller-compiled compute kernels through `backend.Kind.custom` and `backend.Operation.custom`. Built-in CPU devices refuse it, and any caller should query support first:

- **Query and fallback:** ask `backend.supports(d, ?backend.Query{op: backend.Operation.custom{}})` with every fixed slot left `none`. A query that sets `y`, `a`, `b`, `bias` or any `more` slot fails validation before reaching the backend. Devices that refuse `Operation.custom` should take a fallback path.
- **Kernel lifetime and shape:** backend constructors return a `backend.Kernel` recording the owning `device`, opaque `handle`, `release` destructor, expected `bindings` count and expected `param_len` in bytes. Callers own the kernel, treat it as move-only (never copy it by value), keep the device alive with `backend.attach` while it lives, and release it exactly once with `backend.release_kernel` before `backend.close`. `release_kernel` waits on pending work, calls `release(device.context, handle)`, detaches and zeroes the record, and continues teardown even if `sync` reports device loss.
- **Ordered bindings and `Access.write`:** each `backend.Binding` pairs a buffer with `Access.read`, `Access.write` or `Access.read_write`. `Access.write` means the kernel does not read old contents, not permission to discard them: any element the kernel does not write keeps its prior value, so partial-output kernels need `tensor.zeros`, not `tensor.blank`.
- **Whole-buffer layout and word packing:** every binding exposes its buffer in full from byte offset zero, so views pass offsets and strides in `params`. Element layout is backend-defined — for example, Vulkan packs two 16-bit elements into one 32-bit word, so disjoint slices of `half` or `bfloat` can share a word. `apart` checks element spans only and cannot see packed words; avoiding word races is the kernel author's responsibility.
- **Device limits and pointer lifetime:** `dispatch` copies or records `bindings[0..count]` and `params[0..param_len]` before returning and never retains pointers to the `Command`, `Kernel`, `bindings` array or `params` buffer (it may retain buffer and `kernel.handle` references for queued work). A grid or parameter block larger than the device accepts makes `dispatch` return `0`, never a clamped run. Any zero axis in `grid` is a valid no-op that returns `1` without calling `dispatch`.
- **Tensor helper and autograd:** [`kernel.custom`](smll/kernel.md) takes up to `kernel.MAX_BINDINGS` (32) tensor bindings, checks device ownership, released/unloaded state, overflow-safe view reach, zero-stride write aliasing (non-injective sliding windows with non-zero strides are not detected), and pairwise overlap whenever either binding writes, then lowers to `backend.submit`. On a successful non-zero-grid dispatch it bumps `store.version` on every written binding (and its root storage when distinct), tripping `tensor.fresh` for bound parameters. Callers that participate in training compose `kernel.custom` with `ops.attach_reading` and `T.rewind`.

### Check a backend

[`backend.conformance`](smll/backend/conformance.md) checks that a device computes what the contract says. It runs every operation over dense, transposed, spaced, repeated and shared operands, in every mix of precisions the device claims, and compares the whole storage of each output with a scalar reference. It also checks partial transfers, the order of queued commands and that a refused optimizer update writes nothing. The CPU passes it in the unit tests, on one thread and on several.

```mach
var s: conformance.Suite = conformance.Suite{device: ?device, alloc: ?alloc, note: tell};
if (!conformance.run(?s)) { ret 1; }
```

`note` receives every outcome, and `s` counts them. An operation the device does not claim counts as `unsupported`, not as a failure, so look at that count too.

Add a case wherever a kernel of the backend changes, such as the size of a block or of a workgroup. A case states the command and how its operands lie, and `conformance.check` does the rest:

```mach
var c: conformance.Case = conformance.Case{
    name:  "one row more than a block",
    kind:  B.Kind.contract{B.Contraction.product{}},
    dims:  [B.RANK]usize{1, 1, 17, 80},
    inner: 512,
    b:     conformance.Operand{order: conformance.Order.swapped{}, at: 3},
    alpha: 1.0
};
conformance.check(?s, ?c);
```

`conformance.convolutions` and `conformance.poolings` check one shape as the command for each of its operands.

## Performance

### Against PyTorch

[The comparison](../demo/compare/compare.py) runs the same work in SMLL and PyTorch, on inputs and starting weights both compute from one formula. It first checks that both results agree, elements and norm of each product, and the first five losses and the updated weights of each training step. A case that differs is an error and gets no time.

```sh
mach dep pull demo/compare
mach build demo/compare --profile release
uv run demo/compare/compare.py
```

[uv](https://docs.astral.sh/uv/) fetches the PyTorch build the script names into an environment of its own. The script prints the least, median and greatest time of 100 runs after a warmup, and writes every time to `demo/compare/out/compare.json` with the versions and the hardware. Run it while the machine does nothing else.

Median milliseconds on a Ryzen 7 5800X3D and an RTX 2080 SUPER, from SMLL after 0.5.0 (d056ccc), Mach 8.24.0 and PyTorch 2.16. The script ran three times on an idle machine, and each figure is the middle one of its three medians:

| Workload | Precision | SMLL, CPU | PyTorch, CPU | SMLL, Vulkan | PyTorch, CUDA |
| --- | --- | --- | --- | --- | --- |
| 1024 by 1024 product | `single` | 3.3 | 2.9 | 0.69 | 0.24 |
| 1024 by 1024 product | `half` | | | 0.22 | 0.10 |
| 2048 by 2048 product | `single` | 24 | 23 | 2.8 | 1.6 |
| 2048 by 2048 product | `half` | | | 1.0 | 0.45 |
| Perceptron training step, 256 rows | `single` | 1.6 | 1.2 | 0.66 | 0.61 |
| Convolutional training step, 128 images | `single` | 6.2 | 4.3 | 2.5 | 1.2 |

Vulkan matrix products from SMLL 0.17.0 (`513787f`) with `smll-be-vulkan` 0.17.0, Mach 8.24.10 and PyTorch 2.16.0 (CUDA, driver 620.85.02), taking the middle of three medians on the same RTX 2080 SUPER. CPU rows and host-bound small training steps stay on the idle 0.5.0 run above until re-measured on an idle host:

| Workload | Precision | SMLL, Vulkan | PyTorch, CUDA |
| --- | --- | --- | --- |
| 1024 by 1024 product | `single` | 0.48 | 0.24 |
| 1024 by 1024 product | `half` | 0.15 | 0.10 |
| 2048 by 2048 product | `single` | 2.3 | 1.6 |
| 2048 by 2048 product | `half` | 0.58 | 0.46 |

Every timed step ends by reading one number back to the host, so both libraries wait for the device alike. A training step covers the forward pass, the backward pass and AdamW, whose fused form PyTorch uses. PyTorch gets the faster of half and all hardware threads and of both image layouts, and SMLL its defaults. The step of SMLL does more in one respect: it checks the whole update for infinities and NaN before it changes a weight.

### SmolLM2 fine-tuning on 0.17.0

Fine-tuning step times from `demo/finetune` (`4` sequences of `128` tokens) on Vulkan (`smll-be-vulkan` 0.17.0), each from one run after pipeline warm-up, averaged over steps 10 to 50 (40 steps) for `135M` and steps 10 to 20 (10 steps) for `1.7B`:

| Workload | Step time |
| --- | --- |
| SmolLM2-135M full fine-tuning, `--keep` | 155 ms |
| SmolLM2-135M full fine-tuning, checkpointed | 200 ms |
| SmolLM2-135M LoRA adapters, `--keep` | 113 ms |
| SmolLM2-135M LoRA adapters, checkpointed | 163 ms |
| SmolLM2-1.7B LoRA adapters, `--compact` checkpointed | 3.3 s |

`demo/chat --check` matched all `40` greedy tokens per prompt against the PyTorch reference on Vulkan for `135M`, `360M` and `1.7B` (`--compact`). Warmed Vulkan decode and prefill rates are in [Packed weights](#packed-weights).

### Earlier runs

The following tables record an earlier revision running on a Ryzen 7 5800X3D with 16 threads and an RTX 2080 SUPER. They predate activation and row kernel fusion, device-local tensor copies and streaming causal attention. The comparison used PyTorch 2.16 with matching model sizes. To measure your own build, run the [CPU benchmark](../demo/bench/src/main.mach) or the [Vulkan demo](../demo/vulkan/src/main.mach).

| Workload | SMLL, CPU | PyTorch, CPU | SMLL, Vulkan | PyTorch, CUDA |
| --- | --- | --- | --- | --- |
| MNIST residual network, one epoch | 18.7 s | 5.0 s | 6.2 s | 1.9 s |
| MNIST diffusion U-Net, one epoch | 205 s | 47 s | 61 s | 5.0 s |
| Character transformer, one training step | 77 ms | 52 ms | 25 ms | 7.9 ms |
| GPT-2 generation, one token | 25 ms | 35 ms | 11 ms | 6.2 ms |
| ResNet-18, 16 images at 224 by 224 | 400 ms | 130 ms | 58 ms | 8.3 ms |
| MiniLM sentence vectors, 4,892 lines of verse | 14.3 s | 3.6 s | 2.6 s | 0.77 s |
| Whisper tiny, 60 seconds of speech to text | 6.2 s | 2.3 s | 2.2 s | 0.88 s |
| SmolLM2-135M fine-tuning step, 4 by 128 tokens | 3.3 s | 2.0 s | 0.53 s | 0.12 s |
| SmolLM2-135M LoRA step, same tokens | 1.4 s | 0.72 s | 0.27 s | 0.15 s |
| SmolLM2-1.7B LoRA step, 16-bit frozen weights | | | 1.8 s | 0.65 s |

Chat with SmolLM2, in tokens a second, against `generate` in `transformers` 5.27:

| Model | SMLL, CPU | PyTorch, CPU | SMLL, Vulkan | PyTorch, CUDA |
| --- | --- | --- | --- | --- |
| 135M | 38 | 25 | 73 | 42 |
| 360M | 16 | 13 | 52 | 40 |
| 1.7B, 16-bit weights on the GPU | 3.6 | 3.4 | 18 | 39 |

In those runs, a full 135M training step used 6.4 GB of device memory, or 4.5 GB with gradient checkpointing. The PyTorch run used 2.9 GB. Training 1.7B adapters used 5.2 GB in SMLL and 5.0 GB in PyTorch. The MNIST timings include input preparation and uploads for SMLL, while PyTorch used data already on the device.

### Convolution on the CPU

ResNet-18 over 16 images and the `cnn step` of the CPU benchmark, a training step of the MNIST convolutional network on 128 images, before and after convolution became a command of its own. Both sides were built with Mach 8.20.3 and run in turn on a Ryzen 7 5800X3D with 16 threads. Other programs were running, so each time is the best of several runs.

| Workload | Threads | Patches and products | Convolution commands |
| --- | --- | --- | --- |
| ResNet-18, 16 images at 224 by 224 | 16 | 332 ms | 266 ms |
| `cnn step`, single precision | 1 | 58.8 ms | 57.3 ms |
| | 16 | 11.6 ms | 9.6 ms |
| `cnn step`, double precision | 1 | 114 ms | 108 ms |
| | 16 | 30.1 ms | 26.6 ms |
| Depthwise 3 by 3, 256 channels at 28 by 28, 16 images | 1 | 154 ms | 18 ms |
| | 16 | 17 ms | 3.0 ms |

The convolutions of ResNet-18 run at 231 billion multiply-adds a second and its 3 by 3 filters over 64 channels at 240 billion, where a 2048 by 2048 product ran at 251 billion. A product shares its packing between 2,048 rows and a convolution only between its filters. That is also why a network of 16 and 32 filters gains little on one thread.

### Batch normalization at inference

With running statistics, batch normalization is one scale and one shift for each feature. It used to copy the image with its features last and then subtract, divide, multiply and add. The copied order also slowed the rectifiers and additions after it. ResNet-18 over 16 images, with the published weights, before and after it became one command. The CPU column counts user cycles on one thread, which other programs on the machine disturb less than a time. Both sides were built with Mach 8.20.4 and ran on the same machine as above, with an RTX 2080 SUPER.

| Precision | CPU before | CPU after | Vulkan before | Vulkan after |
| --- | --- | --- | --- | --- |
| `single` | 5.60 billion | 4.38 billion | 62 ms | 56 ms |
| `half` | 7.26 billion | 5.45 billion | 86 ms | 80 ms |
| `bfloat` | 6.71 billion | 5.09 billion | 79 ms | 73 ms |

The Vulkan figures are for backend 0.1.1, which has no affine command and multiplies and then adds. Since [smll-be-vulkan#15](https://github.com/briar-systems/smll-be-vulkan/pull/15) the backend has one. With the convolution kernels below, it takes the pass from 18.9 to 17.5 ms in `single`, from 23.5 to 21.5 ms in `half` and from 20.3 to 18.7 ms in `bfloat`, not counting the upload of the images.

### Batch normalization in training

Training used to copy the image with its features last, take the statistics and the result in seven more passes, and send the gradient back through each of them. It now reads the image in the order it is stored: a sum for the mean, one scale and shift that removes it, a sum of squares for the variance, and one scale and shift for the result. The gradient has a closed form, which takes two sums and two scale and shift commands. No command was added for this. Statistics are summed in no less than binary32.

ResNet-18 over 16 images and the residual network of demo/mnist over 128, one training step each, before and after. Both sides were built with Mach 8.20.4 and run in turn on a Ryzen 7 5800X3D and an RTX 2080 SUPER.

| Step | Device | `single` before | `single` after | `half` before | `half` after |
| --- | --- | --- | --- | --- | --- |
| ResNet-18 | CPU, 1 thread | 3509 ms | 2565 ms | 5118 ms | 3105 ms |
| ResNet-18 | CPU, 4 threads | 1203 ms | 855 ms | 1391 ms | 881 ms |
| ResNet-18 | Vulkan | 97.3 ms | 56.3 ms | 116.0 ms | 69.0 ms |
| MNIST | CPU, 1 thread | 54.5 ms | 40.9 ms | 129.8 ms | 68.4 ms |
| MNIST | CPU, 4 threads | 25.2 ms | 19.2 ms | 60.2 ms | 33.4 ms |
| MNIST | Vulkan | 8.5 ms | 7.2 ms | 10.8 ms | 9.0 ms |

The ResNet-18 step holds 1.10 GB on the device in `single` instead of 1.88 GB.

### Pooling on the CPU

Pooling used to copy every window of the image before reducing it, and now reads the windows where they lie. ResNet-18 over 16 images has one 3 by 3 maximum with stride 2, over 64 channels at 112 by 112, and the other rows are pooling alone. Both sides were built with Mach 8.20.4 and run in turn on the Ryzen 7 5800X3D.

| Workload | Threads | Copied windows | Pooling in place |
| --- | --- | --- | --- |
| ResNet-18, 16 images at 224 by 224 | 4 | 237 ms | 214 ms |
| `cnn step`, single precision | 1 | 49.3 ms | 45.1 ms |
| | 4 | 13.5 ms | 12.4 ms |
| Maximum in ResNet-18, `single` | 1 | 37.0 ms | 9.2 ms |
| with its gradient | 1 | 175 ms | 58 ms |
| Maximum in ResNet-18, `bfloat` | 1 | 105 ms | 10.3 ms |
| with its gradient | 1 | 375 ms | 69 ms |
| Average over the same windows, `single` | 1 | 45.5 ms | 8.5 ms |
| with its gradient | 1 | 92 ms | 29 ms |

### Convolution on Vulkan

Since [smll-be-vulkan#13](https://github.com/briar-systems/smll-be-vulkan/pull/13) the backend runs the convolution commands in kernels of their own. ResNet-18 over 16 images in `single`, with the normalization above and the upload of the images, takes 26 ms, where backend 0.1.1 takes 64 ms. Both are the best of six alternated runs on the same machine, built with Mach 8.20.4.

### Pooling on Vulkan

Since [smll-be-vulkan#21](https://github.com/briar-systems/smll-be-vulkan/pull/21) the backend also takes the maximum of windows, and its gradient, where the image lies. An epoch of the convolutional network of `demo/mnist` takes 1.5 s instead of 1.8 on an RTX 2080 SUPER. The first epoch builds the pipelines and takes 3.4 s instead of 3.1.

### Softmax in one command

Softmax used to be a maximum, two subtractions, two exponentials, a sum and a logarithm, and attention added a scale, a mask and tiles of 128 keys, so mixing the values of a 512-token prompt took about 4,800 of its 5,600 commands. It now takes about 500. One command now scales, biases, limits and normalizes whole rows of scores, and one more computes their gradient. SmolLM2-135M in `single` and training steps of a transformer of the size in `demo/shakespeare`, before and after on the CPU. Both sides were built with Mach 8.20.4 and ran in turn on a shared machine, so cycles are the median of five runs and times the best of three. Cycles are user cycles on one thread.

| Workload | Cycles before | Cycles after | 16 threads before | 16 threads after |
| --- | --- | --- | --- | --- |
| Prompt of 512 tokens | 8.1 billion | 6.7 billion | 573 ms | 370 ms |
| One token after it | 0.11 billion | 0.10 billion | 34.8 ms | 29.3 ms |
| Training step, 32 sequences of 64 | 1.22 billion | 1.12 billion | 72 ms | 64 ms |
| Training step, 4 sequences of 512 | 1.86 billion | 1.31 billion | 124 ms | 84 ms |

The Vulkan backend has both commands since [smll-be-vulkan#19](https://github.com/briar-systems/smll-be-vulkan/pull/19). SmolLM2 with `bfloat` weights on an RTX 2080 SUPER, before and after:

| Model | Prompt of 512 tokens | Tokens written |
| --- | --- | --- |
| 135M | 83 to 62 ms | 60 to 124 a second |
| 1.7B | 423 to 399 ms | 28 to 34 a second |

### Activations and normalization on the CPU

The exponential, `sigmoid`, `tanh`, `silu`, `gelu`, `erf`, `gelu_erf` and their gradients are computed in vector lanes, in binary64 for `double` outputs and in binary32 for all others, and so are RMS and layer normalization. Results are the same for any number of threads, with and without AVX2. This is the largest error found, in units in the last place, over at least 16 million arguments in binary32 and 12 million in binary64. They were compared with the exact value of each formula in 113-bit arithmetic.

| Function | `single` | `double` |
| --- | --- | --- |
| `exp` | 1.0 | 1.0 |
| `sigmoid` | 2.7 | 2.7 |
| `tanh` | 2.5 | 2.5 |
| `silu` | 3.5 | 3.5 |
| `gelu` | 3.7 | 3.6 |
| `gelu_erf` | 9.2 | 8.4 |
| gradient of `erf` | 2.4 | 1.7 |

`erf` and the other gradients pass through or close to zero where their terms cancel, so their error is measured against one, or against the value where it is larger. It is at most 4.2 units for `erf` and 2.5 for the gradients. For normalized rows in `single` it was at most 1.8 units against the binary64 reference, over 400 random rows of each of six widths. Where the logistic function or the normal distribution inside an activation falls below the least normal number, near -87 for `silu` and -10 for `gelu` in `single`, only the absolute error stays that small.

Before and after, both built with Mach 8.20.4 and run in turn. Cycles are user cycles on one thread, the median of five runs, and times are the best of three. The training step is for a transformer of the size in `demo/shakespeare`.

| Workload | Cycles before | Cycles after | 1 thread before | 1 thread after | 16 threads before | 16 threads after |
| --- | --- | --- | --- | --- | --- | --- |
| SmolLM2-135M, prompt of 512 tokens | 6.68 billion | 5.29 billion | 1,946 ms | 1,552 ms | 331 ms | 291 ms |
| SmolLM2-135M, one token after it | 99.7 million | 97.9 million | 28.1 ms | 27.4 ms | 27.9 ms | 27.1 ms |
| GPT-2, 512 tokens | 5.25 billion | 4.13 billion | 1,522 ms | 1,211 ms | 231 ms | 202 ms |
| Training step, 32 sequences of 64 | | | 324 ms | 201 ms | 61 ms | 49 ms |

### Packed weights

[INT8 and INT4 weights](quantization.md) against the same dense models on a Ryzen 7 5800X3D with 16 threads and an RTX 2080 SUPER with driver 620.85.02. Packing and warm-up are not part of the timed runs.

SmolLM2 on Vulkan with 16-bit weights and narrow compute from SMLL 0.17.0 (`513787f`), `smll-be-vulkan` 0.17.0 and Mach 8.24.10 (`--device vulkan --dtype bfloat --narrow`), where each time is the best of five runs after one warm-up:

| Model | Projections | Weights | Peak live | Peak reserved | Packing | 512-token prompt | Tokens a second |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 135M | dense | 269 MB | 324 MB | 341 MB | | 15 ms | 199 |
| | INT8 | 176 MB | 231 MB | 248 MB | 0.33 s | 17 ms | 203 |
| | INT4 | 123 MB | 178 MB | 195 MB | 0.32 s | 17 ms | 221 |
| | INT4-min | 123 MB | 178 MB | 195 MB | 0.97 s | 16 ms | 225 |
| 360M | dense | 724 MB | 807 MB | 810 MB | | 27 ms | 157 |
| | INT8 | 448 MB | 532 MB | 535 MB | 0.71 s | 32 ms | 163 |
| | INT4 | 291 MB | 375 MB | 377 MB | 0.67 s | 32 ms | 175 |
| | INT4-min | 291 MB | 375 MB | 377 MB | 2.79 s | 32 ms | 175 |
| 1.7B | dense | 3423 MB | 3746 MB | 3746 MB | | 78 ms | 84 |
| | INT8 | 2014 MB | 2337 MB | 2337 MB | 3.2 s | 93 ms | 86 |
| | INT4 | 1208 MB | 1531 MB | 1532 MB | 3.1 s | 95 ms | 96 |
| | INT4-min | 1208 MB | 1531 MB | 1532 MB | 13.6 s | 95 ms | 97 |

On the CPU with binary32 weights (`--device cpu --dtype single`), measured earlier with Mach 8.20.1 where each time is the best of several runs after a warm-up while other programs used parts of the processor:

| Model | Projections | Weights | Peak live | Peak reserved | Packing | 512-token prompt | Tokens a second |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 135M | dense | 538 MB | 643 MB | 677 MB | | 641 ms | 30 |
| | INT8 | 233 MB | 337 MB | 371 MB | 0.4 s | 868 ms | 45 |
| | INT4 | 180 MB | 284 MB | 318 MB | 0.4 s | 743 ms | 51 |
| 360M | dense | 1447 MB | 1554 MB | 1611 MB | | 1372 ms | 13 |
| | INT8 | 543 MB | 650 MB | 707 MB | 1.1 s | 1691 ms | 24 |
| | INT4 | 386 MB | 492 MB | 549 MB | 0.9 s | 1853 ms | 25 |

Tokens a second are for 64 tokens after the 512-token prompt. The packing time starts from a dense model already on the same device. From the host to the GPU, loading and packing 1.7B together took 6 to 9 seconds in the chat demo.

Quality on two texts, scored in windows of 512 tokens with a stride of 256. Perplexity is lower for a better model. The logit error is the root mean square difference from the dense model over the first 128 tokens of the Shakespeare text. The table was measured on Vulkan. The CPU gives the same Shakespeare perplexity to three decimals for the two models that ran there.

| Model | Projections | Perplexity, [training guide](training.md) | Perplexity, Shakespeare | Logit error |
| --- | --- | --- | --- | --- |
| 135M | dense | 29.80 | 34.13 | |
| | INT8 | 29.79 | 34.22 | 0.14 |
| | INT4 | 36.52 | 44.38 | 2.57 |
| 360M | dense | 20.92 | 23.70 | |
| | INT8 | 20.94 | 23.75 | 0.10 |
| | INT4 | 24.24 | 28.60 | 1.19 |
| 1.7B | dense | 16.33 | 4.15 | |
| | INT8 | 16.36 | 4.13 | 0.21 |
| | INT4 | 18.39 | 9.91 | 1.63 |

INT8 stays within 0.5% of dense everywhere. INT4 raises perplexity by 13% to 23% on the guide, which the models have not seen. The dense 1.7B model has clearly memorized the opening of Shakespeare, and INT4 loses much of that recall.

A single projection, for one row of activations and a batch. Matrices are outputs by inputs:

| Device and matrix | Rows | Dense | INT8 | INT4 |
| --- | --- | --- | --- | --- |
| CPU, 8192 by 4096 | 1 | 1.84 ms | 0.52 ms | 0.49 ms |
| | 64 | 11.2 ms | 14.1 ms | 13.8 ms |
| Vulkan, 8192 by 2048 | 1 | 388 us | 122 us | 104 us |
| | 256 | 1569 us | 1746 us | 1731 us |
| Vulkan, 2048 by 8192 | 1 | 541 us | 136 us | 122 us |
| | 256 | 2671 us | 2882 us | 2868 us |
| Vulkan, 960 by 960 | 1 | 53 us | 44 us | 44 us |
| | 256 | 257 us | 270 us | 267 us |

These figures are for backend 0.1.0, and the dense weights of the single projections were `single`. Since 0.1.1 the GPU reads dense weights a vector at a time for one row. The dense 1.7B model then writes about 25 tokens a second instead of 16, and one row through 8192 by 2048 dense weights takes 150 us in `single` and 80 us in `bfloat`. Packing still saves memory, and gains less speed than the tables show.

Packing does not always pay:

- Batches of many rows run up to 26% slower on the CPU and up to 16% slower on Vulkan, at 16 rows of the smallest matrix. Prompts on the CPU took 16% to 35% longer in the runs above. On Vulkan they took the same time.
- On a 135M model on Vulkan the products are too small a part of each token for packing to help much.
- Packing a large model takes longer than loading it dense, so a short run can finish later overall.
- INT4 is hardly faster than INT8. Choose it for memory.

To repeat these, [download the models](../demo/chat/README.md) and build with `--profile release`. The Shakespeare text is the first 8,192 bytes of the file `demo/shakespeare/fetch.sh` downloads, and the guide text the first 8,192 bytes of `doc/training.md` at commit `bae4cf3`.

```sh
mach run demo/eval --profile release -- --device vulkan --dtype bfloat --dir demo/chat/out/data/1.7B --text text.txt --decode 64 --runs 5 --pack int8
mach run demo/bench --profile release -- --only token --runs 9
mach run demo/bench --profile release -- --only prompt --runs 9
mach run demo/vulkan --profile release -- bench
```

## Limits

- SiLU, both GELU variants and erf each use one elementwise kernel per direction. First-order backward writes directly into the input gradient. Higher derivatives use differentiable operations. General elementwise fusion is still missing.
- On a device without the convolution commands, such as the Vulkan backend up to 0.1.1, unit-stride 1×1 convolutions multiply directly over image channels and other convolutions build a matrix of every patch before multiplying it. That is memory traffic the size of the input times the filter area, and it is why the convolutional rows of the performance table are four to twelve times PyTorch's.
- A tape releases intermediate values only where the program rewinds, as the bundled models do after every block, and a training tape keeps those that backward reads until it has read them. Before the models did so while training, a step took 1.5 to 2 times PyTorch's memory at the 135M size. `autograd.checkpoint` trades a second forward pass for memory.
- Pooling has no ceiling mode, no option to leave the border out of an average, and no returned indices. Padding is constant only.
- CPU products and convolutions sum in binary32 unless the output is `double`, and the scalar reference sums in binary64. A `half` or `bfloat` result is therefore usually the reference's, or its neighbour when the two sums fall on different sides of a halfway point. Where large terms cancel, the small result can be further off. The tests allow a difference of 2^-10 for `half` and 2^-7 for `bfloat`, relative to one plus the size of the result. The thread count never changes a result.
- On the CPU, products of INT8, INT4, and asymmetric 4-bit `INT4_MIN` (`q4_min`) weights with 16-bit activations still run through the scalar reference, and so do products and convolutions of `double` operands with narrower outputs.
- Whisper decodes greedily, without timestamps.
- Sound is read from WAV files only.
- `ops.erf` and `ops.gelu_erf` compute to binary64 precision on `double` tensors (rational Chebyshev approximation); `single` and 16-bit tensors use the 5-term approximation with absolute error up to 1.5e-7 before rounding. Their gradients use the analytic derivatives.
- A graph-recording pass such as `autograd.hessian_vector` rejects gradient checkpoints.
- Automatic mixed precision (`T.Autocast`) narrows matrix products and convolutions; other operations run in the tape precision. See [training](training.md) for `T.Autocast` and `optim.Scaler`.
- The Vulkan backend stores no `double`, `int8`, or `uint8`, and one device runs one command stream at a time.

## Measuring buffer usage

Read `t.memory` for a tape or `device.memory` for all tapes on that device.
`live` counts bytes currently assigned to tensors. `reserved` includes cached
buffers. Views and borrowed parameters count once, on their owning tape.
Call `backend.reset_peaks(?device.memory)` after warmup, then read
`peak_live` and `peak_reserved` after the workload. Tape reset preserves
both peaks. These numbers include capacity rounding and exclude the host
arena, driver allocations and backend scratch space.

## Profiling device kernels

A backend that supports device timestamps populates `device.profiler` with the
optional [`backend.Profiler`](smll/backend.md) hooks (`start`, `label`, `stop`).
A device that cannot time its work (such as the CPU backend, or a GPU queue
with `timestampValidBits` of zero) leaves the hooks `nil` or refuses `start`.

1. Allocate an array of [`backend.Sample`](smll/backend.md) entries and call
   `backend.profile_start(?device, ?samples[0], capacity)` after warmup (call
   `backend.sync(?device)` first for a clean boundary).
2. Optionally call `backend.profile_label(?device, "name")` before submitting
   work, or pass `nil` to clear the label. Each sample records the label that
   was set when its command or transfer was submitted. Library code that sets
   phase labels should save `backend.profile_current(?device)` first and
   restore it in a `fin` block so callers keep their own label.
3. Call `backend.profile_stop(?device, ?seen)` to synchronize the device,
   populate the recorded samples, forget the array and report how many commands
   and transfers were seen. `profile_stop` still calls the backend `stop` hook
   if `sync` fails, returning zero.
4. Pass the recorded samples to [`smll.backend.profile.summarize`](smll/backend/profile.md)
   to fold them into sorted per-`(label, operation)` rows with non-overlapping
   `busy_ns`, `idle_ns`, `span_ns`, gap count and omitted-row count.

Each sample records either a command ([`backend.Work`](smll/backend.md):
`query`, `dims` and `inner`, with `dims` holding the grid followed by ones for a
custom kernel) or a transfer (byte count), along with `start_ns` relative to a
shared run origin and `duration_ns` from the start of its first dispatch to the
end of its last. Use `backend.operation_name(op)` for lowercase operation names.

- A run starts without a label. Work that `dispatch` or `transfer` refuses is
  neither recorded nor counted.
- Samples stand in the order of submission. Work past `capacity` runs untimed
  and is only counted in `seen`.
- Keep the sample array and every label alive until `profile_stop` or
  `backend.close`; backends do not copy strings.
- Profiling adds no barrier and changes no order, so unbarriered commands may
  overlap (`duration_ns` can sum past wall time) and a group's span runs from
  its earliest `start_ns` to its latest `start_ns + duration_ns`.
- When hooks are unset, `profile_start` and `profile_stop` return zero without
  synchronizing and `profile_label` does nothing. `backend.submit` is untouched.
