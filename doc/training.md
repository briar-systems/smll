# Training a model

[SMLL](../README.md) · [API reference](smll/README.md)

## One training step

This fragment uses the model, layers, inputs and labels from the XOR demo. The model and optimizer persist across batches. Create the inputs on the training tape after each reset.

```mach
T.reset(?t);
optim.zero_grad(?model);

val x:      *T.Tensor = T.from(?t, ?shape[0], 2, ?inputs[0], ROWS * FEATURES, 0);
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
2. Use one training tape per forward and backward pass. Its arena owns intermediate values, gradients and operation state. `T.reset` invalidates every tensor and view on that tape but keeps its device buffers, handing them back to requests of the same precision and size class in the next pass, so a loop with a stable working set can stop allocating after warm-up (`t.allocations` counts fresh buffers). `T.zeros` clears a reused buffer and `T.blank` does not, for a result the caller overwrites completely. Buffers left unused for a whole pass are released. Keep epoch-level data on a separate tape.
3. Fill fresh inputs before using them. Treat shared values as immutable during a pass. Parameter binding borrows storage and keeps gradients local until backward. Updates and loads advance parameter versions. Backward rejects stale bindings.
4. Tensor operations return `nil` on failure. The first reason stays in `t.failure` until reset, and `T.name(t.failure)` spells it for a message. Check a result before reading its fields. After a failed pass, reset the tape and rebuild its inputs.
5. Backward seeds a tracked single-element result with one. Gradients are tensors on the tape's device, read with `T.gradient(x)`, and accumulate across passes until `optim.zero_grad`. To accumulate across mini-batches, clear once and step only after the last backward pass. Backward hands the gradient of each intermediate result, and the intermediates of its own rules, back to the tape as soon as nothing reads them, so a pass needs little more memory than its forward half. Only leaves and bound parameters keep their gradients. When `t.retain` is zero, bound parameters whose owning gradient pass stamp is stale and whose local and owning gradient precisions match accumulate directly and unscaled into owning model gradient storage, publishing only when backward and any merges succeed. With `t.retain = 1`, a current owning pass stamp, or differing gradient precisions, gradients accumulate locally on the tape and merge in place at the end; failures before the merge leave prior model gradients intact, while a failure during the merge still leaves direct gradients unpublished but can leave partial accumulation on already-merged fallback parameters (discard them with `optim.zero_grad`).
6. An optimizer step changes everything or nothing. Where an update could leave a non-finite value, it is first tried on the device and checked. Adam and AdamW in `single` or `double` without an L2 penalty skip the trial when the norm of the gradients proves it unnecessary, which it does from the second step on for all but extreme values. Writing a parameter or a moment from outside brings the trial back for one step. A rejected step changes no parameter or optimizer state. With `opt.clip` set the gradient norm is measured and applied in the same pass, and a non-finite norm rejects the step.
7. For inference initialize a tape with `T.init(?t, 0)`. No backward nodes are recorded, dropout returns its input and batch normalization uses its running statistics. Reset the tape between predictions. Within a long prediction, take `T.mark(?t)` once and call `T.rewind(?t, mark, ?x, 1)` after each layer to hand every intermediate but the layer's result back for reuse, which bounds memory by the largest layer. The GPT-2 demo does this for each block.
8. The same call on a training tape says that you will read nothing made since the mark except the tensors you keep. The tape hands back at once what no backward rule reads, and the rest as soon as backward has run the last rule that reads it, so gradients do not change. With `t.retain` set, what rules read stays until reset. The models do this after every block, and a checkpointed segment does it for you. Keep every tensor you still want to look at, such as hidden states for a second loss. Reading any other one, or a view of it, fails with `released`.

## Alternating passes

If two passes alternate between different shapes, each can evict the buffers the other needs. Give each phase its own tape when their lifetimes or training modes differ. Reset each tape when its pass ends. This keeps separate pools even for shapes both phases use.

For sequential phases on one tape, call `T.reset_phase(?t)` between passes and `T.reset(?t)` after the last pass of each cycle. For example, a short pass and a long pass can share buffers of the same size class without the short pass evicting the rest. Only the final reset releases buffers unused for the entire cycle. Keep cycles bounded: using only `reset_phase` can accumulate spares as shapes change. The device can still reclaim spares on allocation failure.

Both resets invalidate local tensors and bindings. Bind parameters again in each pass. Neither reset clears accumulated gradients on the model. Use `optim.zero_grad` at the start of each update, even if the update spans several phases.

## Shapes and operators

A scalar has rank zero. Other dimensions are positive, and a tensor has at most 16 axes. Flat indices follow logical row-major order, including transposed and sliced inputs. Views share both values and gradient storage. `T.reshape` works on any view whose layout allows it: axes split freely, and axes that merge must lie back to back in memory. Use `ops.copy` first when they do not.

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
| Convolution | `[N, C, H, W]`, `[F, C / G, KH, KW]` filters in `G` groups and a `vision.Placement` of strides, zero border and gaps between taps | `[N, F, OH, OW]` |
| Transposed convolution | `[N, C, H, W]`, `[C, F / G, KH, KW]` filters and a `vision.Transposition` | `[N, F, OH, OW]`, the image a convolution of that placement would have read |
| Padding | `[N, C, H, W]` and a `vision.Padding` | A zero border on each side |
| Pooling | `[N, C, H, W]` and a `vision.Window` with an optional border and gaps | `[N, C, OH, OW]` from complete windows, as a maximum or a mean |
| Flatten | `[N, ...]` | `[N, features]` |

Every backward rule is written in differentiable operations, so gradients run on the same device as the forward pass and can themselves be differentiated. Index selections with repeated indices sum their gradients through a segmented scatter, with no atomics and a deterministic result. Scatters reject indices outside the target. Gathers trust their indices, since checking them would need a host round trip on every forward pass.

Masks are ordinary real tensors of zeros and ones that never receive gradients. `ops.greater` and `ops.sign` build them from values, and `ops.where` and `ops.masked_fill` blend with them. A zero weight suppresses even infinities and NaNs. Fractional masks interpolate between the two values. `ops.maximum`, `ops.minimum`, `ops.max_axis` and `ops.min_axis` split the gradient evenly between tied operands. `ops.clamp` passes it through the closed interval, and `ops.abs` has zero slope at the origin. `ops.detach` shares values without a gradient edge, and `ops.attach` gives a value computed that way a reverse rule of its own.

## Losses and layers

| Loss | Notes |
| --- | --- |
| `nn.mse`, `nn.l1` | Mean squared and mean absolute residuals |
| `nn.smooth_l1`, `nn.huber` | Quadratic below a threshold and linear above it |
| `nn.bce_with_logits` | Stable for any logit, with the exact slope `sigmoid(x) - z` everywhere |
| `nn.nll` | Log probabilities and int32 targets, picked on the device |
| `nn.cross_entropy` | Raw scores and host labels, uploaded once as int32 indices |
| `nn.cross_entropy_ignore` | Skip rows with the specified label. The mean uses only retained rows. An entirely ignored batch returns a domain error. |

Use `nn.rmsnorm` with `nn.rescale` for a learned gain, or `nn.layernorm` with `nn.standardize` for a learned gain and bias. Both normalize over the last axis. Their forward passes use one autograd node and their backward passes recompute statistics to support higher derivatives.

`nn.groupnorm` registers PyTorch's `GroupNorm` scale and shift, and `nn.group_normalize` standardizes each group of channels of each sample over its channels and positions, the same in training and inference. `vision.upsample2d` repeats every pixel over a block of whole factors. `ops.leaky_relu`, `ops.elu` and `ops.softplus` take PyTorch's slopes at zero.

`nn.conv1d` registers `[outputs, inputs, width]` filters over sequences shaped `[batch, channels, length]`, applied by `nn.convolve1d` with a stride and a zero border. `nn.linear` registers `<name>.weight` as `[outputs, inputs]` and `<name>.bias`, and `nn.conv2d` registers `[outputs, inputs, height, width]` filters with a bias, both in PyTorch's names and layouts. The last argument of `nn.linear` and of every convolution says whether the layer has a bias at all, as PyTorch's `bias=` does. `nn.grouped_conv2d` splits the channels into groups, one group per channel being a depthwise convolution, and `nn.conv_transpose2d` registers `[inputs, outputs / groups, height, width]` filters. Both load from a PyTorch `state_dict` as saved. `nn.accuracy(?t, logits, targets)` takes the int32 targets of `nn.nll` and returns one untracked scalar, counting a target tied for the top with k others as 1/(k + 1).

`nn.lstm` and `nn.gru` register recurrent cells with weights shaped `[gates * hidden, inputs]` in PyTorch's gate order. `nn.unroll` runs any `nn.Cell` over a sequence shaped `[time, batch, features]` and records every step. The LSTM forget gate starts open. `nn.multihead` projects queries, keys and values, splits heads through views and accepts a causal flag. `nn.positional` computes sinusoidal codes once and keeps them out of saved weights. `nn.padding_bias` builds the bias that hides the filler of a padded batch and `nn.biased_attention` adds a bias to the scores before the softmax. `nn.layernorm` is layer normalization with a learned scale and shift, and `nn.rmsnorm` divides by the root mean square alone and learns only a scale, as Llama-style models do. `nn.encoder` is a pre-norm transformer block with a GELU perceptron.

`nn.freeze(p)` stops training one parameter and `nn.freeze_all(?model)` a whole model: backward computes no gradient for a frozen parameter, and an optimizer initialized afterwards keeps no state or scratch for it, and freezing discards any pending gradient for that parameter. Changing its training status invalidates tapes that already borrowed it. `nn.thaw` undoes it and leaves buffers alone. Choose what trains before `optim.init`. `nn.lora(?m, name, inputs, outputs, rank, alpha)` registers a low-rank correction for a projection as `<name>.lora_A.weight` and `<name>.lora_B.weight`, on any model, and `nn.adapt(?t, layer, x, y)` adds `alpha / rank` times the correction of input `x` to the projection's output `y`.

## Gradient checkpointing

`autograd.checkpoint(?t, f, context, input)` runs `f` on a tape of its own and retains its result and parameter bindings. Backward reruns `f` on another temporary tape to recover the gradients, so the intermediates never outlive a run. The segment records any dropout keys drawn during the first run and replays them in the same order on recomputation, so `nn.dropout` produces the same mask and gradients inside a checkpoint without leaving the stream outside. Other operations with mutable state, such as batch normalization running statistics, must still stay outside it. When `t.retain` is zero, bound parameters inside the segment whose enclosing binding has a stale owning gradient pass stamp and whose local and owning gradient precisions match accumulate directly and unscaled into owning model storage, publishing only after backward and any merges succeed; with `t.retain = 1`, a current owning pass stamp, or differing gradient precisions, segment gradients accumulate locally on the enclosing tape until merged in place at the end. Failures before the merge leave the model's previous gradients intact, while a failure during the merge still leaves direct gradients unpublished but can leave partial accumulation on already-merged fallback parameters (discard them with `optim.zero_grad`). A changed weight or freeze state invalidates the forward pass. A graph-recording backward pass such as `autograd.hessian_vector` rejects checkpoints with a configuration error.

For custom activations, provide an `ops.Unary` value function and derivative to `ops.map`. Binary rules use `ops.zip`, which handles broadcasting and gradient accumulation. These callbacks run on the host. On a device that cannot call host code, SMLL copies the operands to the host, applies the rule and copies the result back. For a custom operation with saved state, allocate that state with `T.reserve`, attach a pull rule with `T.record` and add contributions with `ops.accumulate`. Use `ops.give` for a contribution that the rule computed, or for the gradient of its own output, when it reads neither that tensor nor a view of it afterwards. Its storage can then become the gradient without a copy. The tape then keeps every tensor made before the rule, as it cannot know which ones the rule reads. Attach it with `T.record_reading` instead to state whether it reads the values of its two inputs and its result, and name tensors in its saved state with `T.also_reads`, so that `T.rewind` can hand back the others. The statement has to hold for a backward pass that records a graph as well. `ops.attach_reading` does the same for `ops.attach`.

## Optimizers and schedules

Use `optim.init_with(?opt, ?model, default_method, rate, choose, context)` to assign update rules and rate multipliers per trainable parameter at initialization time. The callback receives `Group{method: default_method, factor: 1.0}` pre-filled and may select any compatible method, including mixing fused AdamW and unfused rules on the same optimizer. Returning zero, an invalid method or a non-positive or non-finite factor fails cleanly and zeroes `opt`. When `model` has zero trainable parameters, `choose` is never called.

Use `optim.assign(?o, parameter, optim.Group{method: optim.adamw(0.0), factor: 0.5})` to update a parameter's group settings without resetting its moments or step count. The method must use the parameter's current algorithm variant and slot count. Global clipping considers all participating gradients together, and measures them again in units of the largest where a square overflows.

`optim.init(?opt, ?model, method, rate)` takes one of these methods. The helpers use the conventional defaults.

| Method | Helper | Rule |
| --- | --- | --- |
| `sgd` | `optim.sgd()`, `optim.momentum(m)` | Gradient descent with optional heavy-ball or Nesterov momentum, dampening and L2 penalty |
| `adam` | `optim.adam()` | Bias-corrected moments with an optional L2 penalty |
| `adamw` | `optim.adamw(decay)` | Adam with decoupled weight decay |
| `rmsprop` | `optim.rmsprop()` | Root mean square scaling with optional momentum |
| `muon` | `optim.muon(decay)` | Momentum with quintic Newton-Schulz orthogonalization and decoupled weight decay for 2D weight matrices |

`optim.muon(decay)` uses PyTorch's default hyperparameters (`momentum = 0.95`, `nesterov = 1`, `epsilon = 1e-7`, `steps = 5`, coefficients `(3.4445, -4.7750, 2.0315)`) and applies strictly to rank-2 parameters (`p.value.rank == 2`). Pass non-2D parameters such as biases, norms and embeddings to AdamW in the same optimizer with `optim.init_with`. For each step, Muon updates the momentum slot with linear interpolation `buf = m * buf + (1 - m) * g`, forms `U = m * buf + (1 - m) * g` when Nesterov is enabled (or `U = buf` otherwise), divides by `||U||_F + epsilon` with peak rescaling when squares may overflow or underflow (leaving an exact zero matrix at zero), runs `steps` quintic Newton-Schulz iterations using the shorter side for the Gram matrix (`U U^T` when `M <= N`, `U^T U` when `M > N`), and applies decoupled decay followed by PyTorch's default `"original"` aspect scaling: `W = (1 - lr * decay) * W - lr * sqrt(max(1, M / N)) * O`. To match Moonlight RMS scaling, set `Group.factor = 0.2 * sqrt(N)` (since `0.2 * sqrt(max(M, N)) / sqrt(max(1, M / N)) = 0.2 * sqrt(N)`). Computations run in the optimizer's accumulation precision (`single` for `half`, `bfloat` and `single` models, `double` for `double` models) using four shared 2D scratch buffers sized strictly to the largest Muon parameter.

Set `opt.warmup` for a linear ramp from zero and `opt.schedule` for what follows: `constant`, `steps` (multiply by `gamma` every `every` steps) or `cosine` (a half cosine to `floor` of the base rate over `period` steps, then held at the floor). `optim.rate(?opt)` reports the rate the next step applies.

Set `opt.clip = optim.Clip.norm{limit}` to bound the L2 norm over every gradient of a step, as PyTorch's `clip_grad_norm_` does. The norm takes one pass over the gradients and one readback, which such an Adam or AdamW step takes in any case, so clipping adds next to nothing there. Over the limit each gradient is scaled by `limit / norm` as its rule reads it. Stored gradients are not modified, and parameters without a gradient in the pass are left out.

### Two-phase updates

When coordinating updates across ranks or validating before mutating weights (see [Consensus optimizer stepping](dist.md#consensus-optimizer-stepping)), split a step with `optim.prepare(?opt, ?plan)`, `optim.commit(?opt, ?plan)`, and `optim.discard(?opt, ?plan)`:

- `optim.prepare(?opt, ?plan)` measures the gradients, computes the candidate moment bound, and runs device trials where needed without modifying parameters, slots, `opt.steps`, or `opt.bound`. It returns `optim.Prepared` (`ready`, `skipped` on a non-finite norm or proposal, or `failed` on invalid state, an active checkout, or a device error).
- On `ready`, `plan` holds an exclusive, single-use `optim.Plan` token bound to `opt` (`opt.plan_active = 1`, unique nonzero `opt.plan_token`). On any non-`ready` outcome, `plan` is zeroed unless it is already the active checkout of `opt`.
- Only one plan may be checked out per `Optimizer` at a time. While a plan is active, `optim.prepare` returns `failed` without disturbing the active checkout, `optim.assign` returns `0`, and `optim.commit` and `optim.discard` reject stale, copied, wrong-owner, post-reinit, or tampered/partially reconstructed plans (returning `0`) without disturbing `opt` or `plan`; `lr`, `scale`, and `bound` are validated bit-for-bit against `opt.plan_lr`, `opt.plan_scale`, and `opt.plan_bound`.
- `opt.bound` stays untouched during `prepare`, `discard`, `skipped`, and `failed`. Transient backend errors (`sel opt.memory.failure.backend`) inside `prepare` clear `opt.memory.failure` before returning `failed` so the optimizer stays usable.
- `optim.commit` reads only the optimizer-stored `plan_lr`, `plan_scale`, and `plan_bound` and always consumes a matching plan, even if a post-checkout check or device dispatch fails. On a mid-commit failure, `opt.bound` resets to `0.0`, the failing state's `version` and `left` are marked `FOREIGN`, and `p.value.store.version` advances when weight writes may be partial (when `apply` fails directly on a non-master parameter, or when copying a master weight back to the parameter fails).
- `optim.discard` releases a matching plan without modifying parameters, slots, `opt.steps`, or `opt.bound`.

Between `prepare` and `commit`, do not mutate model weights, gradients, optimizer moments, or `opt.method`. Always `commit` or `discard` an active plan before `checkpoint`, `restore`, or `dnit`; `io.checkpoint`, `io.restore`, `io.save_checkpoint`, and `io.load_checkpoint` reject an active plan (`opt.plan_active != 0`).

### Automatic mixed precision

Use an FP32 model and tape. Select `T.Autocast.half{}` or
`T.Autocast.bfloat{}` before the forward pass. Matrix products and
convolutions round operands and outputs to the selected format. Reductions,
attention scores, loss and optimizer updates use FP32. The policy survives
`T.reset`. Set `T.Autocast.native{}` to switch it off.

```mach
var scaler: optim.Scaler = optim.scaler();
t.dtype = B.DType.single{};
t.autocast = T.Autocast.half{};

# repeat for each batch, keeping the same scaler
optim.zero_grad(?model);
val loss: *T.Tensor = objective(?t, ?model);
if (!autograd.backward_scaled(?t, loss, scaler.scale)) { ret 0; }
val update: optim.Update = optim.scaled_step(?opt, ?scaler);
if (sel update.failed) { ret 0; }
T.reset(?t);
```

When `t.retain` is zero, fresh bound parameters on an AMP `single` tape accumulate unscaled straight into FP32 owning storage because both local and owning gradients use FP32 (leaving direct gradients unpublished on failure before completion; discard with `optim.zero_grad` if a merge fails).

A skipped update discards overflowing gradients and halves the next
scale. The weights, optimizer moments and schedule stay put. A run of
2,000 successful steps doubles the scale up to 32,768. For gradient
accumulation, use one scale across all microbatches and call
`scaled_step` once. The scaler belongs to the training loop. Save
its fields separately to resume the same growth interval.
`optim.scaler_valid(?scaler)` checks that `scaler` is non-nil with
`interval != 0`, `clean < interval`, and finite `scale` in `[1.0, 32768.0]`,
and `optim.scaler_update(?scaler, update)` applies the same halving or
growth rule (leaving invalid scalers untouched). `optim.scaled_step`
validates and updates through these helpers; a `nil` or invalid scaler
returns `failed` without mutating state.

### Explicit mixed precision

Place a model in `half` or `bfloat` before registration. The optimizer keeps an FP32 master weight per trainable parameter and computes its updates, moments and clipping norm in FP32. The model sees the rounded weights. An update that would overflow the model precision rejects the entire step. Freezing and thawing retain the master weight. Loading fresh weights or writing a parameter replaces its base for the next update.

For an FP16 training tape, use a fixed loss scale to protect small derivatives. With `loss` computed on `t` after clearing gradients, the update is

```mach
val LOSS_SCALE: f64 = 1024.0;

if (!autograd.backward_scaled(?t, loss, LOSS_SCALE)) { ret 0; }
if (!optim.step(?opt)) { ret 0; }
```

The tape's activations and intermediates carry the multiplier. With FP32 parameter gradients, an FP16/BF16 training tape accumulates scaled gradients locally and merges them unscaled into the model at the end. When local and owning gradient precisions match, the owning pass stamp is stale and `t.retain = 0`, backward accumulates directly and `T.gradient(local)` views the unscaled buffer. Failures before the merge leave prior model gradients intact, while a failure during the merge still leaves direct gradients unpublished but can leave partial accumulation on already-merged fallback parameters (discard them with `optim.zero_grad`). Clipping and weight decay use those unscaled values. If scaling overflows, clear gradients and repeat the forward and backward passes with a smaller multiplier. The library does not adjust it automatically.

[`ops.gradient_type`](smll/ops.md#gradient_type) gives the precision for a new gradient buffer. `optim.zero_grad` advances the pass without freeing the old buffer. For example, if backward on the model tape gave a parameter an exclusive `half` gradient, a later backward on a separate `single` tape can merge into that same `half` buffer even though a new one would use `single`. To check the current gradient, call `T.gradient(p.value)`. A `nil` result means no gradient in this pass. Otherwise, read `store.buffer.dtype` on the returned tensor.

Training checkpoints preserve the master weights. Standalone weight files contain the values at the model's storage precision. Use the checkpoint format to resume small updates exactly.

## Second derivatives

Use `autograd.hessian_vector(?t, loss, x, direction)` in place of backward on a fresh training graph. The target must be a dense tracked leaf or the local tensor returned by `T.bind`. Give the direction the same shape. The operation computes the Hessian of the scalar loss with respect to that leaf times the direction. It consumes the tape and leaves persistent model gradients untouched.

The first reverse pass records its own backward rules as a graph, and the second differentiates the gradient along the direction. Custom unary rules supply `second` and binary rules supply `aa`, `ab` and `bb`. A missing rule on the differentiated path produces a configuration error.

## Workspace during training

Convolution on a device with the convolution commands, such as the CPU,
allocates only its result. On other devices it packs at most 1,048,576
patch elements per panel, or one image if larger. It packs them again for the weight gradient. Unit filters
at stride one use the input directly.

Pooling allocates only its result on a device with the pooling commands,
such as the CPU. An average needs only the convolution commands. Other
devices copy every window of the image, and so do the second derivatives
of a maximum.

With more than 128 keys, plain and causal attention save only the output.
On a device with the softmax commands, such as the CPU, forward and
backward compute the probabilities of a block of queries over every key
the block sees, at most 65,536 scores for each head or one query if that
is more. Other devices also save each row's maximum and exponential sum,
and rebuild probabilities in tiles of at most 128 queries by 128 keys.
This covers grouped queries and causal suffixes. Explicit attention biases still use dense scores.
Higher derivatives keep the differentiable graph and recompute a full
key prefix for each query block.
