# SMLL

The simple machine learning library for Mach. Build a model from ordinary Mach records and functions, evaluate it eagerly, and differentiate a scalar loss with a reverse tape. Training runs end to end on any device: values, gradients and optimizer state stay where the tape is placed.

Storage comes in five precisions: `double` (the default), `single`, `half`, `bfloat` and `int32`. Set `t.dtype = backend.DType.single{}` after initializing a tape to allocate new results in single precision. Call `nn.place(?model, ?device, dtype)` before registering layers to choose where and how parameters live. `ops.cast` converts between precisions and is differentiable between real ones. SMLL uses `mach-std` for allocation, randomness and files, `mach-math` for transcendental functions and `mach-json` for safetensors headers.

## Try it

Run from the checkout root with Mach 8.19.2 and the dependencies pinned in each manifest.

```sh
mach dep pull .
mach build .
mach test .

mach dep pull demo/xor
mach build demo/xor
mach run demo/xor

mach dep pull demo/regression
mach build demo/regression
mach run demo/regression

demo/mnist/fetch.sh
mach dep pull demo/mnist
mach build demo/mnist
mach run demo/mnist
```

The demos use local path dependencies. Repeat their dependency pulls after editing the library to refresh the copied sources.

- [XOR](demo/xor/src/main.mach) trains a two-layer classifier with tanh, cross-entropy and Adam. It checks that all four correct classes receive more than 99% probability.
- [Regression](demo/regression/src/main.mach) fits `y = 3x - 2` using shuffled mini-batches and SGD. It saves the weights in both formats, reloads each into a newly initialized model and checks the prediction at 4.
- [MNIST](demo/mnist/src/main.mach) trains a two-layer classifier with Adam through the parallel loader and checks that test accuracy passes 97% after three epochs. Run it with `mach run demo/mnist --profile release -- host` or `-- vulkan` to choose the device. `fetch.sh` downloads the IDX archives, verifies their SHA-256 sums and decompresses them into `demo/mnist/data`. The demo links the Vulkan loader, so on Linux it installs std's thread backend from `mach-posix-threads`, as any program that links a C library and spawns threads must.
- [Shakespeare](demo/shakespeare/src/main.mach) trains a three-block character-level transformer on Tiny Shakespeare with AdamW, warmup and a cosine schedule, checks that the loss falls below 2.0, then samples 500 characters from it. It takes the same `host` or `vulkan` argument, and `fetch.sh` downloads the corpus.
- [GPT-2](demo/gpt2/src/main.mach) runs the published GPT-2 (124M) weights. `fetch.sh` downloads `model.safetensors` and the tokenizer files, the model is declared under the tensor names of that file and filled by `safetensors.load`, and text goes through the byte-level BPE [tokenizer](src/tokenizer.mach). `mach run demo/gpt2 --profile release -- vulkan` checks three prompts against [values recorded from PyTorch](demo/gpt2/reference.json): identical token ids, next-token logits within 0.01 and an identical 30-token greedy continuation. A third argument is continued as a prompt instead, as in `-- vulkan "The meaning of life is"`.
- [Bench](demo/bench/src/main.mach) times products, elementwise chains, axis reductions and a two-layer MLP training step on one CPU thread and on many, in single and double precision. It is a local tool: build it with `mach build demo/bench --profile release` and run `out/linux-x86_64/release/bin/bench` from `demo/bench`, with `--threads n`, `--runs n` and `--large` for 2048 products.

## One training step

This fragment uses the model, layers, inputs and labels from the XOR demo. The model and optimizer persist across batches. Create the inputs on the training tape after each reset.

```mach
T.reset(?t);
optim.zero_grad(?model);

val h:      *T.Tensor = ops.tanh(?t, nn.forward(?t, hidden, x));
val logits: *T.Tensor = nn.forward(?t, output, h);
val loss:   *T.Tensor = nn.cross_entropy(?t, logits, ?labels[0], ROWS);
if (loss == nil) { ret 4; }

if (!autograd.backward(?t, loss)) { ret 5; }
if (!optim.step(?opt)) { ret 6; }
```

Pass raw scores to cross-entropy. Apply softmax separately when you need class probabilities.

## Ownership and failure

1. Initialize an `nn.Model`, then register layers and parameters. Create the optimizer after the final registration. Keep the model, optimizer and tapes at stable addresses. Release them in reverse order with `fin`.
2. Use one training tape per forward and backward pass. Its arena owns intermediate values, gradients and operation state. `T.reset` invalidates every tensor and view on that tape but keeps its device buffers, handing them back zeroed to requests of the same precision and size in the next pass, so a steady training loop stops allocating after its first step (`t.allocations` counts requests that reached the device). Buffers left unused for a whole pass are released. Keep epoch-level data on a separate tape.
3. Fill fresh inputs before using them. Treat shared values as immutable during a pass. Parameter binding borrows storage and keeps gradients local until backward. Updates and loads advance parameter versions. Backward rejects stale bindings.
4. Tensor operations return `nil` on failure. The first reason stays in `t.failure` until reset. Check a result before reading its fields. After a failed pass, reset the tape and rebuild its inputs.
5. Backward seeds a tracked single-element result with one. Gradients are tensors on the tape's device, read with `T.gradient(x)`, and accumulate across passes until `optim.zero_grad`. To accumulate across mini-batches, clear once and step only after the last backward pass.
6. An optimizer step proposes every update on the device and checks the proposals for non-finite values before changing anything. A rejected step changes no parameter or optimizer state.
7. For inference initialize a tape with `T.init(?t, 0)`. No backward nodes are recorded, dropout returns its input and batch normalization uses its running statistics. Reset the tape between predictions.

## Shapes and operators

A scalar has rank zero. Other dimensions are positive, and a tensor has at most 16 axes. Flat indices follow logical row-major order, including transposed and sliced inputs. Views share both values and gradient storage. Use `ops.copy` before reshaping a noncontiguous view.

| Operation | Input | Output |
| --- | --- | --- |
| Elementwise binary | Right-aligned axes of equal size or size one | Broadcast shape |
| Matrix product | `[..., M, K]` and `[..., K, N]` | `[..., M, N]` with broadcast batches |
| Linear layer | `[..., rows, inputs]` | `[..., rows, outputs]` |
| Axis reduction | Any valid axis | Same rank, reduced axis of length one |
| Index select | Any tensor, an axis and an int32 index vector of length `n` | The axis replaced by `n` |
| Scatter add | A base, an axis, `n` int32 indices and `n` source slices | The base shape with slices summed in |
| Take along | Any tensor and int32 indices of its rank, equal except along the axis | The index shape |
| Concatenation | Equal shapes except along one axis | Joined along that axis |
| Stack | Equal shapes | A new axis of length `count` |
| Split and select | Lengths along one axis, or one coordinate | Views sharing values and gradients |
| Embedding lookup | int32 ids of length `n` | `[n, width]` |
| Batch normalization | Features along a chosen axis | Same shape |
| Attention | Queries and keys of equal depth, one value per key | One weighted value per query |
| Convolution | `[N, C, H, W]` and `[F, C, KH, KW]` | `[N, F, OH, OW]` using complete windows |

Every backward rule is written in differentiable operations, so gradients run on the same device as the forward pass and can themselves be differentiated. Index selections with repeated indices sum their gradients through a segmented scatter, with no atomics and a deterministic result. Scatters reject indices outside the target. Gathers trust their indices, since checking them would need a host round trip on every forward pass.

Masks are ordinary real tensors of zeros and ones that never receive gradients. `ops.greater` and `ops.sign` build them from values, and `ops.where` and `ops.masked_fill` blend with them. Unselected operands must be finite, because the blend multiplies them by zero. `ops.maximum`, `ops.minimum`, `ops.max_axis` and `ops.min_axis` split the gradient evenly between tied operands. `ops.clamp` passes it through the closed interval, and `ops.abs` has zero slope at the origin. `ops.detach` shares values without a gradient edge, and `ops.attach` gives a value computed that way a reverse rule of its own.

## Losses and layers

| Loss | Notes |
| --- | --- |
| `nn.mse`, `nn.l1` | Mean squared and mean absolute residuals |
| `nn.smooth_l1`, `nn.huber` | Quadratic below a threshold and linear above it |
| `nn.bce_with_logits` | Stable for any logit, with the exact slope `sigmoid(x) - z` everywhere |
| `nn.nll` | Log probabilities and int32 targets, picked on the device |
| `nn.cross_entropy` | Raw scores and host labels, uploaded once as int32 indices |

`nn.lstm` and `nn.gru` register recurrent cells. `nn.unroll` runs any `nn.Cell` over a sequence shaped `[time, batch, features]` and records every step. The LSTM forget gate starts open. `nn.multihead` projects queries, keys and values, splits heads through views and accepts a causal flag. `nn.positional` computes sinusoidal codes once and keeps them out of saved weights. `nn.layernorm` is layer normalization with a learned scale and shift. `nn.encoder` is a pre-norm transformer block with a GELU perceptron.

## Gradient checkpointing

`autograd.checkpoint(?t, f, context, input)` runs `f` on a tape of its own and keeps only its result. Backward reruns `f` on another temporary tape to recover the gradients, so the intermediates never outlive a run. The function must compute the same values on every run, so leave dropout and batch normalization statistics outside it. Parameters it binds receive their gradients when backward reaches the checkpoint. A graph-recording backward pass such as `autograd.hessian_vector` rejects checkpoints with a configuration error.

For custom activations, provide an `ops.Unary` value function and derivative to `ops.map`. Binary rules use `ops.zip`, which handles broadcasting and gradient accumulation. These callbacks run on the host. On a device that cannot call host code, SMLL copies the operands to the host, applies the rule and copies the result back. For a custom operation with saved state, allocate that state with `T.reserve`, attach a pull rule with `T.record` and add contributions with `ops.accumulate`.

## Optimizers and schedules

`optim.init(?opt, ?model, method, rate)` takes one of these methods. The helpers use the conventional defaults.

| Method | Helper | Rule |
| --- | --- | --- |
| `sgd` | `optim.sgd()`, `optim.momentum(m)` | Gradient descent with optional heavy-ball or Nesterov momentum, dampening and L2 penalty |
| `adam` | `optim.adam()` | Bias-corrected moments with an optional L2 penalty |
| `adamw` | `optim.adamw(decay)` | Adam with decoupled weight decay |
| `rmsprop` | `optim.rmsprop()` | Root mean square scaling with optional momentum |

Set `opt.warmup` for a linear ramp from zero and `opt.schedule` for what follows: `constant`, `steps` (multiply by `gamma` every `every` steps) or `cosine` (a half cosine to `floor` of the base rate over `period` steps, then held at the floor). `optim.rate(?opt)` reports the rate the next step applies.

## Second derivatives

Use `autograd.hessian_vector(?t, loss, x, direction)` in place of backward on a fresh training graph. The target must be a dense tracked leaf or the local tensor returned by `T.bind`. Give the direction the same shape. The operation computes the Hessian of the scalar loss with respect to that leaf times the direction. It consumes the tape and leaves persistent model gradients untouched.

The first reverse pass records its own backward rules as a graph, and the second differentiates the gradient along the direction. Custom unary rules supply `second` and binary rules supply `aa`, `ab` and `bb`. A missing rule on the differentiated path produces a configuration error.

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

## Saving weights

`safetensors.save` and `safetensors.load` exchange weights by parameter name with other tools. Each tensor keeps its storage precision on save and converts to the parameter's precision on load. A loading model may register its parameters in any order, and tensors it lacks are ignored. The whole file is checked before any parameter changes. Parameter names must need no JSON escaping.

`io.save` and `io.load` use a compact versioned format keyed by registration order and shapes. Recreate the same architecture in the same order before loading.

For training, call `io.save_checkpoint` after an optimizer step. Recreate the model with the same parameter order and precisions, initialize the same optimizer method and call `io.load_checkpoint`. The checkpoint restores weights, learning rate, step counts, optimizer state and the model random stream. It clears accumulated gradients. Keep the dataset cursor and any independent random streams in your training program.

## Reference

[Browse the generated API reference](doc/smll/README.md). Edit the Mach docstrings in `src/` and regenerate with `mach doc .`. Check the canonical layout with `mach fmt --check .`.

## Devices

CPU execution is built in. The shared `cpu.HOST` device runs every command on the calling thread. `cpu.driver()` opens a CPU device that owns one worker per hardware thread, and `cpu.configured(?config)` chooses the count through `cpu.Config`. Opened devices split large commands over disjoint ranges of their output, so every result is bitwise identical to `cpu.HOST`, and host callbacks may run on several threads at once. Single and double precision products pack their operands into cache-blocked panels for register-tiled kernels, with AVX2 and FMA selected at run time on x86-64. Every output sums its contraction in fixed blocks, so products also match across thread counts. Fills, copies, rectifiers, arithmetic, sums and maxima over contiguous single and double precision rows run in vector lanes that reproduce the scalar reference bit for bit. On Linux a program that links a C library is loader-hosted and starts no std threads until it installs a host-thread backend, as `demo/mnist` does with `mach-posix-threads`. Without one the device runs every command on the calling thread and `cpu.threads` reports one. Applications choose any number of devices explicitly. The [device interface](doc/smll/backend.md) is shared by the [CPU implementation](src/backend/cpu.mach) and the [Vulkan package](backends/vulkan). The latter is a separate Mach project in this checkout. Only its consumers pull Vulkan bindings and compile shaders.

1. Get a driver and call `driver.enumerate(driver.context)`. Open an adapter with `driver.open(driver.context, index, ?device)`. Keep the resulting device at a stable address.
2. Call `T.place(?t, ?device)` before allocating on a tape, and `nn.place(?model, ?device, dtype)` before registering parameters. The default is the shared CPU device. Reset preserves placement.
3. Check `device.supports` for the operation and precision you need. A rejected kernel records a backend error. Submissions and uploads queue in order and may complete asynchronously. Downloads, host reads and buffer releases wait for the work they depend on. Call `backend.sync(?device)` to wait explicitly.
4. Use `T.transfer(?dst, x, tracked)` to copy logical elements across tapes or devices. It uses the destination precision and starts a new leaf, so gradients do not cross this boundary. Shared views and parameter bindings stay on their original device.
5. Release all borrowing tapes before calling `backend.close(?device)`. Closing a device with live tapes fails. Serialize calls to each device.

### Vulkan

[Device implementation](backends/vulkan/src/device.mach) · [Shader](backends/vulkan/src/compute.mach) · [Reference](backends/vulkan/doc/smll_be_vk/README.md) · [Demo](demo/vulkan/src/main.mach)

```sh
mach dep pull backends/vulkan
mach build backends/vulkan
mach dep pull demo/vulkan
mach build demo/vulkan
mach run demo/vulkan
```

The Vulkan package requires Vulkan 1.1 and no optional device feature. It stores `single`, `half`, `bfloat` and `int32` tensors. Commands whose operands are all `int32` compute in exact 32-bit integers, and the 16-bit precisions pack two elements per word and compute in `single`. Tensors live in device-local memory, or in mapped memory on devices that share it with the host. Commands, zero fills and uploads are recorded into a ring of frames, each with its own command buffer, descriptor pool, staging range and fence, so a training step queues without host round trips until something is read back. Each frame tracks the buffers it has read and written and places a barrier only where a command depends on an earlier one. Released buffers are kept for reuse up to a fixed budget.

Elementwise operations, gathers and scatters use one invocation per output. Products run in a register-blocked kernel that keeps each invocation's outputs in registers and streams operand slabs through shared memory. Reductions and long contractions use one workgroup per output with a shared-memory tree, and split very long inner axes into two passes through a device scratch buffer. The demo checks every mode, every precision, hazard ordering, gradients, host callbacks and a full AdamW training run against the host device. `mach run demo/vulkan --profile release -- bench` times products, small commands and a training step.

To add another backend, implement `backend.Driver` and populate the callbacks on `backend.Device`. A command computes `y = alpha * op(a, b) + beta * y` over a rank-four output space of strided views, as [the reference device](src/backend/cpu.mach) shows for every operation. Each allocation belongs to a tape, which recycles it across resets after clearing it with a `fill` command, and releases it once it goes a whole pass unused or the tape is destroyed. Draw buffer metadata from the allocator passed to `allocate` and return it in `release`. Copy any command metadata needed after dispatch. Order uploads after earlier commands, and complete all queued work before returning from synchronization. The application imports the implementation alongside SMLL.
