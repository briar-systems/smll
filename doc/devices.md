# Devices and performance

[SMLL](../README.md) · [API reference](smll/README.md)

## Devices

CPU execution is built in. The shared `cpu.HOST` device runs every command on the calling thread. `cpu.driver()` opens a CPU device that owns one worker per hardware thread, and `cpu.configured(?config)` chooses the count through `cpu.Config`. Opened devices split large commands over disjoint ranges of their output, so every result is bitwise identical to `cpu.HOST`, and host callbacks may run on several threads at once. Single and double precision products pack their operands into cache-blocked panels for register-tiled kernels, with AVX2 and FMA selected at run time on x86-64. Every output sums its contraction in fixed blocks, so products also match across thread counts. A product with fewer than four rows or columns, such as one token through a layer, skips the packing and reads its operands in place. Fills, copies, rectifiers, arithmetic, sums and maxima over contiguous single and double precision rows run in vector lanes that reproduce the scalar reference bit for bit. On Linux a program that links a C library is loader-hosted and starts no std threads until it installs a host-thread backend, as `demo/mnist` does with `mach-posix-threads`. Without one the device runs every command on the calling thread and `cpu.threads` reports one. Applications choose any number of devices explicitly. The [device interface](smll/backend.md) is shared by the [CPU implementation](../src/backend/cpu.mach) and the [Vulkan package](../backends/vulkan). The latter is a separate Mach project in this checkout. Only its consumers pull Vulkan bindings and compile shaders.

1. Get a driver and call `driver.enumerate(driver.context)`. Open an adapter with `driver.open(driver.context, index, ?device)`. Keep the resulting device at a stable address.
2. Call `T.place(?t, ?device)` before allocating on a tape, and `nn.place(?model, ?device, dtype)` before registering parameters. The default is the shared CPU device. Reset preserves placement.
3. Check `device.supports` for the operation and precision you need. A rejected kernel records a backend error. Submissions and uploads queue in order and may complete asynchronously. Downloads, host reads and buffer releases wait for the work they depend on. Call `backend.sync(?device)` to wait explicitly.
4. Use `T.transfer(?dst, x, tracked)` to copy logical elements across tapes or devices. Copies within one device stay on that device, including transposed views and precision changes. The copy uses the destination precision and starts a new leaf, so gradients do not cross this boundary. Shared views and parameter bindings stay on their original device.
5. Release all borrowing tapes before calling `backend.close(?device)`. Closing a device with live tapes fails. Serialize calls to each device.

### Vulkan

[Device implementation](../backends/vulkan/src/device.mach) · [Shader](../backends/vulkan/src/compute.mach) · [Reference](../backends/vulkan/doc/smll_be_vk/README.md) · [Demo](../demo/vulkan/src/main.mach)

```sh
mach dep pull backends/vulkan
mach build backends/vulkan
mach dep pull demo/vulkan
mach build demo/vulkan
mach run demo/vulkan
```

The Vulkan package requires Vulkan 1.1 and no optional device feature. It stores `single`, `half`, `bfloat` and `int32` tensors. Commands whose operands are all `int32` compute in exact 32-bit integers, and the 16-bit precisions pack two elements per word and compute in `single`. Tensors live in device-local memory, or in mapped memory on devices that share it with the host. Commands, zero fills and uploads are recorded into a ring of frames, each with its own command buffer, descriptor pool, staging range and fence, so a training step queues without host round trips until something is read back. Each frame tracks the buffers it has read and written and places a barrier only where a command depends on an earlier one. Buffers are bound to regions of shared 64 MiB memory blocks, so allocating a tensor rarely reaches the driver, and emptied blocks are kept up to a fixed budget.

Elementwise operations, gathers and scatters use one invocation per output. Products run in a register-blocked kernel that keeps each invocation's outputs in registers and streams operand slabs through shared memory. Reductions and long contractions use one workgroup per output with a shared-memory tree, and split very long inner axes into two passes through a device scratch buffer. The demo checks every mode, every precision, hazard ordering, gradients, host callbacks and a full AdamW training run against the host device. `mach run demo/vulkan --profile release -- bench` times products, small commands and a training step.

To add another backend, implement `backend.Driver` and populate the callbacks on `backend.Device`. A command computes `y = alpha * op(a, b) + beta * y` over a rank-four output space of strided views, as [the reference device](../src/backend/cpu.mach) shows for every operation. Each allocation belongs to a tape, which recycles it across resets, clearing it with a `fill` command unless the next result overwrites it whole, and releases it once it goes a whole pass unused or the tape is destroyed. Draw buffer metadata from the allocator passed to `allocate` and return it in `release`. Copy any command metadata needed after dispatch. Order uploads after earlier commands, and complete all queued work before returning from synchronization. The application imports the implementation alongside SMLL.

## Performance

Historical measurements on one idle machine with an earlier revision of SMLL and a Ryzen 7 5800X3D (16 threads) and an RTX 2080 SUPER, against PyTorch 2.16 running the same models with the same sizes. The demos and the two bench programs print the SMLL figures.

| Workload | SMLL, CPU | PyTorch, CPU | SMLL, Vulkan | PyTorch, CUDA |
| --- | --- | --- | --- | --- |
| 1024 by 1024 product, single precision | 4.6 ms | 3.1 ms | 0.56 ms | 0.28 ms |
| 2048 by 2048 product, single precision | 34 ms | 23 ms | 2.8 ms | 2.0 ms |
| MNIST perceptron, one epoch | 1.1 s | 0.74 s | 0.80 s | 0.35 s |
| MNIST convolutional network, one epoch | 10.6 s | 4.9 s | 3.6 s | 0.54 s |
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

Generating text matches PyTorch or beats it on a CPU and with the smaller models on a GPU. Classifying images with ResNet-18 takes three times as long on a CPU and seven on a GPU, and sentence vectors take four and three and a half. Speech to text takes two and a half times as long on both, and SMLL on the GPU is as fast as PyTorch on the CPU. Training on a CPU takes 1.5 to 2.2 times as long as PyTorch, and 3.7 times for the residual network, whose batch normalizations are many small elementwise passes. Training on a GPU takes two to seven times as long, least for adapters and most for the small convolutional network. Training memory is larger too: a full 135M step takes 6.4 GB of device memory, or 4.5 with gradient checkpointing, where PyTorch takes 2.9, and 1.7B adapters take 5.2 against 5.0. The MNIST figures favour PyTorch slightly, since its data sat preloaded on the device while SMLL's epoch reads, normalizes and uploads every batch through the loader. The gap on a GPU is mostly elementwise work: each activation, normalization and gradient is its own dispatch and its own buffer, where PyTorch fuses or hand-writes them. Features came first, and fusing those passes is the next performance step.

## Limits

- SiLU, both GELU variants and erf each use one elementwise kernel per direction. First-order backward writes directly into the input gradient. Higher derivatives use differentiable operations. General elementwise fusion is still missing.
- Unit-stride 1×1 convolutions multiply directly over image channels. Other convolutions build a matrix of every patch before multiplying it, which is memory traffic the size of the input times the filter area. It is why the convolutional rows of the performance table are four to twelve times PyTorch's.
- A training tape keeps every forward value until it is reset, since backward reads them. An inference pass releases them only where the program rewinds. Training therefore takes 1.5 to 2 times PyTorch's memory at the 135M size, and `autograd.checkpoint` trades a second forward pass for most of the difference.
- Pooling has no ceiling mode, no option to leave the border out of an average, and no returned indices. Padding is constant only.
- A weights file is read whole into host memory before its tensors are uploaded.
- CPU products on `half` and `bfloat` storage are several times slower than on `single`. Vulkan computes both at full speed.
- Dropout masks are drawn on the host and uploaded.
- Whisper's decoder runs over every token so far for each new one, without keeping the keys and values of the earlier ones, and decodes greedily without timestamps.
- Sound is read from WAV files only.
- `ops.erf` and `ops.gelu_erf` use an erf approximation with absolute error up to 1.5e-7 before rounding, even for double precision. Their gradients use the analytic derivatives.
- A graph-recording pass such as `autograd.hessian_vector` rejects gradient checkpoints.
- Mixed precision uses explicit tape and model placement. There is no automatic per-operation precision selection or dynamic loss scaling.
- The Vulkan backend stores no `double`, and one device runs one command stream at a time.
