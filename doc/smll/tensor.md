[smll](README.md) / **tensor**

# smll.tensor

tensor storage, zero-copy views and reverse-mode differentiation. reset ends every borrow on a tape

Source: [`src/tensor.mach`](../../src/tensor.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Error`](#error) | `tag` | first failure recorded by a tape |
| [`DType`](#dtype) | `tag` | representation of tensor values in memory |
| [`Product`](#product) | `rec` | one matrix in a batch, with offsets in physical elements |
| [`Kernel`](#kernel) | `rec` | synchronous matrix kernel selected by the caller |
| [`Tape`](#tape) | `rec` | owns a single forward pass and at most one backward pass |
| [`Storage`](#storage) | `rec` | physical elements shared by all views of an allocation |
| [`Tensor`](#tensor) | `rec` | strided view of floating point elements |
| [`Node`](#node) | `rec` | backward callback and saved inputs for one operation |

| Functions | |
| :--- | :--- |
| [`init_with`](#init_with) | initialize a tape over a caller-supplied allocator |
| [`init`](#init) | initialize a page-backed tape |
| [`dnit`](#dnit) | release all tape allocations and invalidate its tensors |
| [`reset`](#reset) | discard tensors, bindings and errors for the next pass |
| [`fail`](#fail) | retain the first error when an operation fails |
| [`reserve`](#reserve) | allocate zeroed operation state until reset |
| [`valid`](#valid) | check ownership and earlier errors before using an input |
| [`zeros`](#zeros) | allocate dense zero-filled storage in row-major order |
| [`matrix`](#matrix) | allocate a dense zero-filled matrix |
| [`from`](#from) | copy row-major values into a dense tensor |
| [`scalar`](#scalar) | create a constant rank-zero tensor |
| [`position`](#position) | map a logical index to storage without bounds checks |
| [`read`](#read) | read a physical element for a kernel without a bounds check |
| [`write`](#write) | initialize a physical element before exposing its tensor to a graph |
| [`get`](#get) | read a logical element in row-major order |
| [`tracked`](#tracked) | check for gradient storage |
| [`accumulate`](#accumulate) | add a contribution to a tracked tensor during backward |
| [`record`](#record) | attach a reverse rule when the output tracks gradients |
| [`record_edges`](#record_edges) | record a rule whose edges can also propagate directional derivatives |
| [`tangent`](#tangent) | read a directional derivative during a differentiable rule |
| [`edge`](#edge) | propagate one scalar dependency in the current sweep |
| [`hessian_vector`](#hessian_vector) | differentiate a scalar gradient along one direction without materializing the Hessian |
| [`backward`](#backward) | seed a scalar with one and accumulate gradients into reachable parameters |
| [`bind`](#bind) | borrow a dense parameter once per tape and check its version before backward |
| [`transpose`](#transpose) | swap two axes without copying values |
| [`slice`](#slice) | take a contiguous range along one axis |
| [`reshape`](#reshape) | reinterpret contiguous elements without copying |

---

## Types

### Error

```mach
pub tag Error: u8 {
    ok;
    allocation;
    shape;
    bounds;
    foreign;
    consumed;
    stale;
    domain;
    backend;
    configuration;
}
```

first failure recorded by a tape

| Case | Payload | |
| :--- | :--- | :--- |
| `ok` |  | no failure |
| `allocation` |  | arena could not satisfy a request |
| `shape` |  | invalid dimensions or layout |
| `bounds` |  | index or axis outside the tensor |
| `foreign` |  | missing input or another tape owns it |
| `consumed` |  | a completed backward pass requires reset |
| `stale` |  | a parameter changed after binding |
| `domain` |  | value outside the operation domain |
| `backend` |  | a selected device kernel failed |
| `configuration` |  | invalid operation settings |

### DType

```mach
pub tag DType: u8 {
    double;
    single;
}
```

representation of tensor values in memory. gradients use f64 in both modes

| Case | Payload | |
| :--- | :--- | :--- |
| `double` |  | IEEE binary64, the default |
| `single` |  | IEEE binary32 |

### Product

```mach
pub rec Product {
    a:     *Tensor;
    b:     *Tensor;
    y:     *Tensor;
    left:  usize;
    right: usize;
    out:   usize;
    rows:  usize;
    cols:  usize;
    inner: usize;
}
```

one matrix in a batch, with offsets in physical elements

| Field | Type | |
| :--- | :--- | :--- |
| `a` | `*Tensor` | left operand with final dimensions [m, k] |
| `b` | `*Tensor` | right operand with final dimensions [k, n] |
| `y` | `*Tensor` | dense destination with final dimensions [m, n] |
| `left` | `usize` | start of the left matrix |
| `right` | `usize` | start of the right matrix |
| `out` | `usize` | start of the output matrix |
| `rows` | `usize` | number of output rows |
| `cols` | `usize` | number of output columns |
| `inner` | `usize` | contraction length |

### Kernel

```mach
pub rec Kernel {
    context: ptr;
    run:     fun(ptr, *Product) u1;
}
```

synchronous matrix kernel selected by the caller

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | borrowed state valid through the last dispatch |
| `run` | `fun(ptr, *Product) u1` | write all result elements and return one on success, nil selects the CPU |

### Tape

```mach
pub rec Tape {
    pool:     std.allocator.arena.Arena;
    alloc:    std.allocator.Allocator;
    failure:  Error;
    dtype:    DType;
    kernel:   Kernel;
    training: u1;
    consumed: u1;
    first:    *Node;
    forward:  u1;
    last:     *Node;
    bindings: *Binding;
}
```

owns a single forward pass and at most one backward pass. keep its address stable

| Field | Type | |
| :--- | :--- | :--- |
| `pool` | `std.allocator.arena.Arena` | arena holding all temporary allocations |
| `alloc` | `std.allocator.Allocator` | allocator backed by pool |
| `failure` | `Error` | first failure, cleared by reset |
| `dtype` | `DType` | storage precision for newly allocated tensors |
| `kernel` | `Kernel` | matrix product implementation retained across resets |
| `training` | `u1` | whether new tensors can track gradients |
| `consumed` | `u1` | whether backward has run |
| `first` | `*Node` | first recorded operation for directional replay |
| `forward` | `u1` | whether edge propagates tangents |
| `last` | `*Node` | newest operation in reverse order |
| `bindings` | `*Binding` | borrowed parameters and their versions |

### Storage

```mach
pub rec Storage {
    dtype:     DType;
    data:      ptr;
    grad:      *f64;
    root:      *Tensor;
    tangent:   *f64;
    curvature: *f64;
    active:    u1;
    version:   u64;
    owner:     *Tensor;
}
```

physical elements shared by all views of an allocation

| Field | Type | |
| :--- | :--- | :--- |
| `dtype` | `DType` | representation of the values |
| `data` | `ptr` | dense values, immutable after use in a graph |
| `grad` | `*f64` | adjoints indexed like data, nil when untracked |
| `root` | `*Tensor` | local dense tensor, shared by views |
| `tangent` | `*f64` | optional forward directional derivatives |
| `curvature` | `*f64` | optional directional derivatives of the gradient |
| `active` | `u1` | whether a gradient reached this storage |
| `version` | `u64` | incremented on weight updates and loads |
| `owner` | `*Tensor` | original dense tensor, nil for borrowed storage |

### Tensor

```mach
pub rec Tensor {
    tape:    *Tape;
    store:   *Storage;
    rank:    usize;
    dims:    *usize;
    strides: *usize;
    offset:  usize;
    count:   usize;
}
```

strided view of floating point elements. all pointers expire on tape reset or destruction

| Field | Type | |
| :--- | :--- | :--- |
| `tape` | `*Tape` | owning tape |
| `store` | `*Storage` | shared values and gradients |
| `rank` | `usize` | number of axes, zero for a scalar |
| `dims` | `*usize` | positive size along each axis |
| `strides` | `*usize` | distance in elements for each axis |
| `offset` | `usize` | first physical element |
| `count` | `usize` | number of logical elements |

### Node

```mach
pub rec Node {
    next:           *Node;
    differentiable: u1;
    prev:           *Node;
    output:         *Tensor;
    left:           *Tensor;
    right:          *Tensor;
    context:        ptr;
    pull:           fun(*Node);
}
```

backward callback and saved inputs for one operation

| Field | Type | |
| :--- | :--- | :--- |
| `next` | `*Node` | next operation in creation order |
| `differentiable` | `u1` | whether the callback supports directional replay |
| `prev` | `*Node` | next older operation |
| `output` | `*Tensor` | dense result holding upstream gradients |
| `left` | `*Tensor` | first input |
| `right` | `*Tensor` | optional second input |
| `context` | `ptr` | operation state valid through backward |
| `pull` | `fun(*Node)` | callback accumulating into input gradients |

## Functions

### init_with

```mach
pub fun init_with(t: *Tape, backing: *std.allocator.Allocator, training: u1) u1
```

initialize a tape over a caller-supplied allocator

| Parameter | |
| :--- | :--- |
| `t` | uninitialized destination |
| `backing` | allocator whose backing state outlives the tape |
| `training` | enable gradient recording |
| **returns** | one on success, zero on allocation failure |

### init

```mach
pub fun init(t: *Tape, training: u1) u1
```

initialize a page-backed tape

| Parameter | |
| :--- | :--- |
| `t` | uninitialized destination |
| `training` | enable gradient recording |
| **returns** | one on success, zero on allocation failure |

### dnit

```mach
pub fun dnit(t: *Tape)
```

release all tape allocations and invalidate its tensors

| Parameter | |
| :--- | :--- |
| `t` | initialized tape |

### reset

```mach
pub fun reset(t: *Tape)
```

discard tensors, bindings and errors for the next pass

| Parameter | |
| :--- | :--- |
| `t` | initialized tape whose values are no longer needed |

### fail

```mach
pub fun fail(t: *Tape, e: Error) *Tensor
```

retain the first error when an operation fails

| Parameter | |
| :--- | :--- |
| `t` | destination tape |
| `e` | reason for failure |
| **returns** | nil for propagation |

### reserve

```mach
pub fun reserve[T](t: *Tape, n: usize) *T
```

allocate zeroed operation state until reset

| Parameter | |
| :--- | :--- |
| `[T]` | element type |
| `t` | tape owning the result and any saved gradients |
| `n` | positive element count |
| **returns** | storage or nil on failure |

### valid

```mach
pub fun valid(t: *Tape, x: *Tensor) u1
```

check ownership and earlier errors before using an input

| Parameter | |
| :--- | :--- |
| `t` | current tape |
| `x` | input tensor on this tape |
| **returns** | one if the tensor is usable on this tape |

### zeros

```mach
pub fun zeros(t: *Tape, dims: *usize, rank: usize, tracked: u1) *Tensor
```

allocate dense zero-filled storage in row-major order

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of dimensions |
| `tracked` | request a gradient buffer when training |
| **returns** | new tensor or nil on failure |

### matrix

```mach
pub fun matrix(t: *Tape, rows: usize, cols: usize, tracked: u1) *Tensor
```

allocate a dense zero-filled matrix

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `rows` | positive row count |
| `cols` | positive column count |
| `tracked` | request a gradient buffer when training |
| **returns** | matrix or nil on failure |

### from

```mach
pub fun from(t: *Tape, dims: *usize, rank: usize, values: *f64, n: usize, tracked: u1) *Tensor
```

copy row-major values into a dense tensor

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of dimensions |
| `values` | pointer to n readable values |
| `n` | element count, equal to the product of dimensions |
| `tracked` | request a gradient buffer when training |
| **returns** | new tensor or nil on failure |

### scalar

```mach
pub fun scalar(t: *Tape, v: f64) *Tensor
```

create a constant rank-zero tensor

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `v` | scalar value |
| **returns** | tensor or nil on failure |

### position

```mach
pub fun position(x: *Tensor, index: usize) usize
```

map a logical index to storage without bounds checks

| Parameter | |
| :--- | :--- |
| `x` | strided tensor |
| `index` | row-major index below count |
| **returns** | physical element index including offset |

### read

```mach
pub fun read(x: *Tensor, p: usize) f64
```

read a physical element for a kernel without a bounds check

| Parameter | |
| :--- | :--- |
| `x` | live tensor |
| `p` | physical index including the view offset |
| **returns** | value widened to f64 |

### write

```mach
pub fun write(x: *Tensor, p: usize, value: f64)
```

initialize a physical element before exposing its tensor to a graph

| Parameter | |
| :--- | :--- |
| `x` | destination tensor |
| `p` | valid physical index including the view offset |
| `value` | value rounded to the storage precision |

### get

```mach
pub fun get(x: *Tensor, index: usize) f64
```

read a logical element in row-major order

| Parameter | |
| :--- | :--- |
| `x` | live tensor |
| `index` | zero-based flat index |
| **returns** | element value, or zero with a bounds error recorded |

### tracked

```mach
pub fun tracked(x: *Tensor) u1
```

check for gradient storage

| Parameter | |
| :--- | :--- |
| `x` | tensor or nil |
| **returns** | one if a gradient buffer exists |

### accumulate

```mach
pub fun accumulate(x: *Tensor, p: usize, g: f64)
```

add a contribution to a tracked tensor during backward

| Parameter | |
| :--- | :--- |
| `x` | target tensor |
| `p` | valid physical index from position |
| `g` | gradient contribution |

### record

```mach
pub fun record(y: *Tensor, a: *Tensor, b: *Tensor, context: ptr, pull: fun(*Node)) *Tensor
```

attach a reverse rule when the output tracks gradients

| Parameter | |
| :--- | :--- |
| `y` | fresh dense output |
| `a` | first input |
| `b` | optional second input |
| `context` | state valid until backward completes |
| `pull` | reverse rule that adds input gradients |
| **returns** | output or nil on failure |

### record_edges

```mach
pub fun record_edges(y: *Tensor, a: *Tensor, b: *Tensor, context: ptr, rule: fun(*Node)) *Tensor
```

record a rule whose edges can also propagate directional derivatives

| Parameter | |
| :--- | :--- |
| `y` | fresh dense output |
| `a` | first input |
| `b` | optional second input |
| `context` | saved operation state |
| `rule` | callback using edge for each nonzero local partial |
| **returns** | output or nil on failure |

### tangent

```mach
pub fun tangent(x: *Tensor, p: usize) f64
```

read a directional derivative during a differentiable rule

| Parameter | |
| :--- | :--- |
| `x` | input tensor |
| `p` | physical element index |
| **returns** | seeded or propagated tangent, zero for a constant input |

### edge

```mach
pub fun edge(y: *Tensor, d: usize, x: *Tensor, p: usize, partial: f64, change: f64)
```

propagate one scalar dependency in the current sweep

| Parameter | |
| :--- | :--- |
| `y` | dense operation result |
| `d` | output index |
| `x` | input tensor |
| `p` | physical input index |
| `partial` | derivative of output d with respect to input p |
| `change` | directional derivative of that partial |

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

### bind

```mach
pub fun bind(t: *Tape, source: *Tensor) *Tensor
```

borrow a dense parameter once per tape and check its version before backward

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `source` | original tracked tensor that outlives this pass |
| **returns** | local tensor or nil on failure |

### transpose

```mach
pub fun transpose(t: *Tape, x: *Tensor, a: usize, b: usize) *Tensor
```

swap two axes without copying values

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `a` | first axis |
| `b` | second axis |
| **returns** | shared view or nil on failure |

### slice

```mach
pub fun slice(t: *Tape, x: *Tensor, axis: usize, start: usize, length: usize) *Tensor
```

take a contiguous range along one axis

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `axis` | axis to narrow |
| `start` | first included coordinate |
| `length` | positive number of coordinates |
| **returns** | shared view or nil on failure |

### reshape

```mach
pub fun reshape(t: *Tape, x: *Tensor, dims: *usize, rank: usize) *Tensor
```

reinterpret contiguous elements without copying. use ops.copy for strided inputs

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of dimensions |
| **returns** | shared view or nil on failure |

