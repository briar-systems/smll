# SMLL

The simple machine learning library for Mach. Build a model from ordinary Mach records and functions, evaluate it eagerly, and differentiate a scalar loss with a reverse tape.

The CPU implementation supports dense `f32` and `f64` storage and strided views. Set `t.dtype = T.DType.single{}` after initialization to allocate new results in single precision. Set `model.memory.dtype` before registering layers to store their parameters in single precision. Double precision is the default. Gradients and optimizer moments use `f64` in both modes. It uses `mach-std` for allocation, randomness and files, and `mach-math` for exponentials and logarithms.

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
```

The demos use local path dependencies. Repeat their dependency pulls after editing the library to refresh the copied sources.

- [XOR](demo/xor/src/main.mach) trains a two-layer classifier with tanh, cross-entropy and Adam. It checks that all four correct classes receive more than 99% probability.
- [Regression](demo/regression/src/main.mach) fits `y = 3x - 2` using shuffled mini-batches and SGD. It saves weights to `out/regression.smll`, reloads them into a newly initialized model and checks the prediction at 4.

## One training step

This fragment uses the model, layers, inputs and labels from the XOR demo. The model and optimizer persist across batches. Create the inputs on the training tape after each reset.

```mach
optim.zero_grad(?model);

val h:      *T.Tensor = ops.tanh(?t, nn.forward(?t, hidden, x));
val logits: *T.Tensor = nn.forward(?t, output, h);
val loss:   *T.Tensor = nn.cross_entropy(?t, logits, ?labels[0], ROWS);
if (loss == nil) { ret 4; }

if (!T.backward(?t, loss)) { ret 5; }
if (!optim.step(?opt)) { ret 6; }
```

Pass raw scores to cross-entropy. Apply softmax separately when you need class probabilities.

## Ownership and failure

1. Initialize an `nn.Model`, then register layers and parameters. Create the optimizer after the final registration. Keep the model, optimizer and tapes at stable addresses. Release them in reverse order with `fin`.
2. Use one training tape per forward and backward pass. Its arena owns intermediate values, gradients and operation state. `T.reset` invalidates every tensor and view on that tape. Keep epoch-level data on a separate tape.
3. Fill fresh inputs before using them. Treat shared values as immutable during a pass. Parameter binding borrows storage and keeps gradients local until backward. Updates and loads advance parameter versions. Backward rejects stale bindings. Direct writes through raw pointers bypass this check.
4. Tensor operations return `nil` on failure. The first reason stays in `t.failure` until reset. Check a result before reading its fields. After a failed pass, reset the tape and rebuild its inputs.
5. Backward seeds a tracked single-element result with one. Gradients accumulate across passes until `optim.zero_grad`. An optimizer step checks every proposed update before changing any parameter. To accumulate across mini-batches, clear once and step only after the last backward pass.
6. For inference initialize a tape with `T.init(?t, 0)`. No backward nodes are recorded and dropout returns its input. Reset the tape between predictions.

## Shapes and operators

A scalar has rank zero. Other dimensions are positive. Flat indices follow logical row-major order, including transposed and sliced inputs. Views share both values and gradient storage. Use `ops.copy` before reshaping a noncontiguous view.

| Operation | Input | Output |
| --- | --- | --- |
| Elementwise binary | Right-aligned axes of equal size or size one | Broadcast shape |
| Matrix product | `[..., M, K]` and `[..., K, N]` | `[..., M, N]` with broadcast batches |
| Linear layer | `[..., rows, inputs]` | `[..., rows, outputs]` |
| Axis reduction | Any valid axis | Same rank, reduced axis of length one |
| Attention | Queries and keys of equal depth, one value per key | One weighted value per query |
| Convolution | `[N, C, H, W]` and `[F, C, KH, KW]` | `[N, F, OH, OW]` using complete windows |

For custom activations, provide an `ops.Unary` value function and derivative to `ops.map`. Binary rules use `ops.zip`, which handles broadcasting and gradient accumulation. For a custom operation with saved state, allocate that state with `T.reserve`, attach a callback with `T.record` and add contributions with `T.accumulate`.

## Second derivatives

Use `T.hessian_vector(?t, loss, x, direction)` in place of backward on a fresh training graph. The target must be a dense tracked leaf or the local tensor returned by `T.bind`. Give the direction the same shape. The operation computes the Hessian of the scalar loss with respect to that leaf times the direction. It consumes the tape and leaves persistent model gradients untouched.

A forward pass propagates directional derivatives through the recorded graph. A reverse pass then differentiates the gradient along that direction. Custom unary rules supply `second` and binary rules supply `aa`, `ab` and `bb`. A missing rule on the differentiated path produces a configuration error.

## Saving weights

The versioned little-endian format stores registration order, shapes and values. Recreate the same architecture in the same order before loading. Equal-shaped parameters exchanged by the caller cannot be distinguished. The file omits optimizer moments, random state and model configuration. Initialize a new optimizer after loading weights.

For training, call `io.save_checkpoint` after an optimizer step. Recreate the model with the same parameter order and precisions, initialize the same optimizer method and call `io.load_checkpoint`. The checkpoint restores weights, learning rate, Adam moments and decay factors, and the model random stream. It clears accumulated gradients. Keep the dataset cursor and any independent random streams in your training program.

## Reference

[Browse the generated API reference](doc/smll/README.md). Edit the Mach docstrings in `src/` and regenerate with `mach doc .`. Check the canonical layout with `mach fmt --check .`.

## Devices

CPU execution is built in. Applications choose any number of devices explicitly. The [device interface](doc/smll/backend.md) is shared by the [CPU implementation](src/backend/cpu.mach) and [Vulkan package](backends/vulkan). The latter is a separate Mach project in this checkout. Only its consumers pull Vulkan bindings and compile shaders.

1. Get a driver and call `driver.enumerate(driver.context)`. Open an adapter with `driver.open(driver.context, index, ?device)`. Keep the resulting device at a stable address.
2. Call `T.place(?t, ?device)` before allocating on a tape. Place `model.memory` on the same device before registering parameters. The default is the shared CPU device. Reset preserves placement.
3. Check `device.supports` for the operation and dtype you need. A rejected kernel records a backend error. Device submissions may complete asynchronously. Host reads and reset synchronize outstanding work. Call `backend.sync(?device)` to wait explicitly.
4. Use `T.transfer(?dst, x, tracked)` to copy logical elements across tapes or devices. It uses the destination precision and starts a new leaf, so gradients do not cross this boundary. Shared views and parameter bindings stay on their original device.
5. Release all borrowing tapes before calling `backend.close(?device)`. Closing a device with live tapes fails. Serialize calls to each device.

### Vulkan

[Device implementation](backends/vulkan/src/device.mach) · [Reference](backends/vulkan/doc/smll_be_vk/README.md) · [Demo](demo/vulkan/src/main.mach)

```sh
mach dep pull backends/vulkan
mach build backends/vulkan
mach dep pull demo/vulkan
mach build demo/vulkan
mach run demo/vulkan
```

The Vulkan package uses one command table per instance and device. It requires Vulkan 1.1 and coherent host-visible storage. Binary32 tensors live in mapped Vulkan buffers. Matrix products use shared-memory tiles. Addition, subtraction, multiplication, division and ReLU dispatch directly on strided views. Reductions, reverse rules and optimizer updates currently execute on the host. The Vulkan demo tests two logical devices, queue reuse, explicit transfers, strided products and gradients.

To add another backend, implement `backend.Driver` and populate the callbacks on `backend.Device`. Each allocation belongs to a tape, so operation metadata can be temporary while buffers remain live until reset or destruction. Copy any command metadata needed after dispatch. Complete all queued accesses before returning from synchronization. The application imports the implementation alongside SMLL.
