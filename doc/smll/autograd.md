[smll](README.md) / **autograd**

# smll.autograd

reverse-mode differentiation over a recorded tape, with Hessian-vector products by differentiating backward again

Source: [`src/autograd.mach`](../../src/autograd.mach)

| Functions | |
| :--- | :--- |
| [`backward`](#backward) | seed a scalar with one and accumulate gradients into reachable parameters |
| [`backward_scaled`](#backward_scaled) | seed backward with a larger gradient to protect small derivatives in narrow arithmetic |
| [`checkpoint`](#checkpoint) | evaluate f without keeping its intermediates, recomputing them during backward to save memory |
| [`hessian_vector`](#hessian_vector) | differentiate a scalar gradient along one direction without materializing the Hessian |

---

## Functions

### backward

```mach
pub fun backward(t: *Tape, loss: *Tensor) u1
```

seed a scalar with one and accumulate gradients into reachable parameters

| Parameter | |
| :--- | :--- |
| `t` | unused training tape |
| `loss` | tracked single-element result |
| **returns** | one on success, zero with the error in failure |

### backward_scaled

```mach
pub fun backward_scaled(t: *Tape, loss: *Tensor, scale: f64) u1
```

seed backward with a larger gradient to protect small derivatives in narrow arithmetic

gradients on this tape carry the scale. when t.retain is zero, fresh bound parameters accumulate
unscaled straight into their owning model gradient storage (including inside recomputed segments)
and are published only if the full backward pass succeeds. when t.retain is set or a parameter
already holds a gradient from this pass, contributions accumulate scaled on the tape and merge at
the end, leaving prior model gradients intact on failure. on direct passes T.gradient(local) views
the unscaled owning gradient buffer; set t.retain = 1 for an isolated scaled local copy

| Parameter | |
| :--- | :--- |
| `t` | unused training tape |
| `loss` | tracked single-element result |
| `scale` | finite multiplier of at least one, exactly representable in the tape precision |
| **returns** | one on success, zero with the error on t |

### checkpoint

```mach
pub fun checkpoint(t: *Tape, f: fun(*Tape, ptr, *Tensor) *Tensor, context: ptr, input: *Tensor) *Tensor
```

evaluate f without keeping its intermediates, recomputing them during backward to save memory

every run uses the scratch tape of t, whose buffers serve the next run. t keeps the input, result,
parameter bindings, and any dropout keys drawn during the first run so backward rejects stale weights
and replays exact keys on recomputation. f must otherwise be deterministic as running statistics would
advance twice. a graph-recording backward pass such as hessian_vector rejects the node with a
configuration error

| Parameter | |
| :--- | :--- |
| `t` | training or inference tape owning the input and the result |
| `f` | function building the result from its tape, context and input |
| `context` | state passed to every run |
| `input` | tensor on t |
| **returns** | dense copy of f's result on t, recorded as one node, or nil on failure |

### hessian_vector

```mach
pub fun hessian_vector(t: *Tape, loss: *Tensor, x: *Tensor, direction: *Tensor) *Tensor
```

differentiate a scalar gradient along one direction without materializing the Hessian

| Parameter | |
| :--- | :--- |
| `t` | unconsumed training tape, consumed on success |
| `loss` | tracked scalar output |
| `x` | dense tracked leaf or bound parameter on the tape |
| `direction` | same shape as x, interpreted as constant |
| **returns** | Hessian times direction, or nil on failure. persistent model gradients are unchanged |

