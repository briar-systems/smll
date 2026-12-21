[smll](README.md) / **backend**

# smll.backend

typed device interface. a backend owns its resources and the application selects devices explicitly

Source: [`src/backend.mach`](../../src/backend.mach)

| Type | | |
| :--- | :--- | :--- |
| [`DType`](#dtype) | `tag` | representation of tensor elements in device storage |
| [`Operation`](#operation) | `tag` | operations understood by the device dispatcher |
| [`Buffer`](#buffer) | `rec` | storage shared by every view and parameter binding |
| [`View`](#view) | `rec` | strided addressing of one operand over the output coordinates |
| [`Window`](#window) | `rec` | offsets between successive copies of a sliding window, in elements |
| [`Command`](#command) | `rec` | one dispatch over a rank-four output space: y = alpha * op(a, b) + beta * y |
| [`Memory`](#memory) | `rec` | device buffer capacity in bytes, including size class rounding |
| [`Device`](#device) | `rec` | one open device |
| [`Driver`](#driver) | `rec` | application-supplied factory, independent of the device lifetime |

| Functions | |
| :--- | :--- |
| [`rowwise`](#rowwise) | whether an operation consumes complete dense rows of width inner |
| [`activation_gradient`](#activation_gradient) | identify activation kernels that read an incoming gradient as their second operand |
| [`packed`](#packed) | identify products whose second operand holds packed weights |
| [`floating_only`](#floating_only) | whether a kernel requires floating-point storage for its output |
| [`reset_peaks`](#reset_peaks) | begin a new measurement window without changing the buffers |
| [`size`](#size) | bytes per element of a representation |
| [`real`](#real) | whether a representation holds real numbers |
| [`accumulation`](#accumulation) | precision for persistent gradients, master weights and optimizer arithmetic |
| [`load`](#load) | decode one element of host-visible storage |
| [`store`](#store) | encode one element of host-visible storage, rounding to the representation |
| [`recode`](#recode) | convert aligned elements from one representation to another, rounding as store does |
| [`command`](#command-1) | a command for one operation with unit scale that overwrites its output |
| [`count`](#count) | number of output elements a command addresses |
| [`sync`](#sync) | wait for all outstanding operations on a device |
| [`close`](#close) | release an idle device, refusing to invalidate live tapes |
| [`tap`](#tap) | expand a window command into the copy for one tap |
| [`submit`](#submit) | enqueue a command only when every operand resides on the destination device |
| [`transfer`](#transfer) | copy a byte range between host memory and a device allocation in submission order |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `RANK` | `usize` | `4` | axes in one command |

## Types

### DType

```mach
pub tag DType: u8 {
    double;
    single;
    half;
    bfloat;
    int32;
}
```

representation of tensor elements in device storage

| Case | Payload | |
| :--- | :--- | :--- |
| `double` |  | binary64 |
| `single` |  | binary32 |
| `half` |  | binary16 |
| `bfloat` |  | upper half of a binary32, rounded to nearest even |
| `int32` |  | two's complement 32-bit integer, used for indices |

### Operation

```mach
pub tag Operation: u8 {
    fill;
    copy;
    add;
    sub;
    mul;
    div;
    relu;
    step;
    sigmoid;
    tanh;
    exp;
    log;
    sqrt;
    product;
    sum;
    maximum;
    gather;
    scatter;
    unary;
    binary;
    weight;
    silu;
    gelu;
    erf;
    gelu_erf;
    silu_grad;
    gelu_grad;
    erf_grad;
    gelu_erf_grad;
    rms;
    layer;
    entropy;
    entropy_grad;
    windows;
    adaptive;
    q4;
    q8;
}
```

operations understood by the device dispatcher. a and b address elements at each output coordinate

| Case | Payload | |
| :--- | :--- | :--- |
| `fill` |  | every output element is alpha, no inputs are read |
| `copy` |  | a, converting between precisions |
| `add` |  | a + b |
| `sub` |  | a - b |
| `mul` |  | a * b |
| `div` |  | a / b |
| `relu` |  | max(a, 0) |
| `step` |  | one where a is positive, otherwise zero |
| `sigmoid` |  | logistic function of a |
| `tanh` |  | hyperbolic tangent of a |
| `exp` |  | natural exponential of a |
| `log` |  | natural logarithm of a |
| `sqrt` |  | square root of a |
| `product` |  | sum over k of a[k] * b[k] along the inner axis |
| `sum` |  | sum over k of a[k] along the inner axis |
| `maximum` |  | maximum over k of a[k] along the inner axis |
| `gather` |  | a at row b, where b holds int32 row numbers and a.step is the row stride |
| `scatter` |  | segmented row sums described by an int32 plan in b, see Command |
| `unary` |  | caller-provided scalar map of a, host backends only |
| `binary` |  | caller-provided scalar zip of a and b, host backends only |
| `weight` |  | zero when b is zero, otherwise a * b. suppresses non-finite masked values |
| `silu` |  | sigmoid linear unit |
| `gelu` |  | Gaussian error linear unit with the tanh approximation |
| `erf` |  | Gaussian error function |
| `gelu_erf` |  | Gaussian error linear unit with the error function |
| `silu_grad` |  | incoming gradient times the slope of silu at the first operand |
| `gelu_grad` |  | incoming gradient times the slope of gelu at the first operand |
| `erf_grad` |  | incoming gradient times the slope of erf at the first operand |
| `gelu_erf_grad` |  | incoming gradient times the slope of gelu_erf at the first operand |
| `rms` |  | root mean square normalization with gain |
| `layer` |  | centered layer normalization with gain |
| `entropy` |  | sparse negative log likelihood from logits |
| `entropy_grad` |  | softmax minus the target indicator |
| `windows` |  | ordered copies for each filter tap, independent across channels and images |
| `adaptive` |  | a / (sqrt(b) + epsilon), with the usual output blend |
| `q4` |  | product with packed four-bit weight rows in b |
| `q8` |  | product with packed eight-bit weight rows in b |

### Buffer

```mach
pub rec Buffer {
    device: *Device;
    dtype:  DType;
    bytes:  usize;
    handle: ptr;
    mapped: ptr;
    next:   *Buffer;
    pass:   u64;
}
```

storage shared by every view and parameter binding

| Field | Type | |
| :--- | :--- | :--- |
| `device` | `*Device` | device owning the allocation |
| `dtype` | `DType` | representation of the values |
| `bytes` | `usize` | size of the logical allocation in bytes |
| `handle` | `ptr` | opaque backend allocation |
| `mapped` | `ptr` | optional coherent host mapping, nil when only transfer reaches the values |
| `next` | `*Buffer` | previous allocation on this tape |
| `pass` | `u64` | pass of the owning tape that last handed the allocation out |

### View

```mach
pub rec View {
    buffer:  *Buffer;
    offset:  usize;
    strides: [RANK]usize;
    step:    usize;
}
```

strided addressing of one operand over the output coordinates

| Field | Type | |
| :--- | :--- | :--- |
| `buffer` | `*Buffer` | borrowed allocation |
| `offset` | `usize` | first physical element |
| `strides` | `[RANK]usize` | element distance per output axis, zero to broadcast |
| `step` | `usize` | element distance along the inner axis of products, reductions and indexed operations |

### Window

```mach
pub rec Window {
    height: usize;
    width:  usize;
    ay:     usize;
    ax:     usize;
    yy:     usize;
    yx:     usize;
}
```

offsets between successive copies of a sliding window, in elements

| Field | Type | |
| :--- | :--- | :--- |
| `height` | `usize` | filter rows |
| `width` | `usize` | filter columns |
| `ay` | `usize` | input row advance |
| `ax` | `usize` | input column advance |
| `yy` | `usize` | output row advance |
| `yx` | `usize` | output column advance |

### Command

```mach
pub rec Command {
    op:      Operation;
    a:       View;
    b:       View;
    y:       View;
    dims:    [RANK]usize;
    inner:   usize;
    epsilon: f64;
    alpha:   f64;
    beta:    f64;
    unary:   fun(f64) f64;
    binary:  fun(f64, f64) f64;
    window:  *Window;
}
```

one dispatch over a rank-four output space: y = alpha * op(a, b) + beta * y

for scatter the output space is [1, 1, segments, columns] and b holds the plan
[rows of each segment | segment starts, one more than segments | source rows in segment order].
segment s adds source rows starts[s] to starts[s + 1] into row rows[s] of y, using a.step and y.step
as row strides and the last strides for columns. rows are distinct, so no two writers overlap

q4 and q8 multiply inner contiguous features of a by the packed row starting at word b, whose storage is int32.
a row is one block for every 32 features, the last one padded, laid out as smll.backend.packing says

rowwise commands use [1, 1, rows, 1] and one contiguous input row of inner values per coordinate.
stride 2 advances between rows. b is a shared gain vector for normalization or one int32 index per
row for entropy. entropy emits one scalar per row, the other row operations emit inner values

| Field | Type | |
| :--- | :--- | :--- |
| `op` | `Operation` | requested operation |
| `a` | `View` | first input |
| `b` | `View` | second input or index plan, unused by unary operations |
| `y` | `View` | output, addressing each element at most once |
| `dims` | `[RANK]usize` | output extents, leading axes padded with one |
| `inner` | `usize` | contraction, reduction, segment-plan length or width of a dense row |
| `epsilon` | `f64` | stabilizer inside the root for normalization or outside for adaptive updates |
| `alpha` | `f64` | scale applied to the operation result, or the value written by fill |
| `beta` | `f64` | scale applied to the previous output, zero to overwrite without reading |
| `unary` | `fun(f64) f64` | scalar rule for unary operations |
| `binary` | `fun(f64, f64) f64` | scalar rule for binary operations |
| `window` | `*Window` | tap offsets for a window copy over [channels, batch, rows, columns] |

### Memory

```mach
pub rec Memory {
    live:          usize;
    reserved:      usize;
    peak_live:     usize;
    peak_reserved: usize;
}
```

device buffer capacity in bytes, including size class rounding

| Field | Type | |
| :--- | :--- | :--- |
| `live` | `usize` | capacity in use by tensors |
| `reserved` | `usize` | live and spare capacity held by tapes |
| `peak_live` | `usize` | greatest live capacity since the last reset of the peaks |
| `peak_reserved` | `usize` | greatest reserved capacity over that interval |

### Device

```mach
pub rec Device {
    context:     ptr;
    supports:    fun(ptr, Operation, DType) u1;
    allocate:    fun(ptr, *std.allocator.Allocator, *Buffer) u1;
    release:     fun(ptr, *Buffer);
    transfer:    fun(ptr, *Buffer, usize, ptr, usize, u1) u1;
    dispatch:    fun(ptr, *Command) u1;
    synchronize: fun(ptr) u1;
    close:       fun(ptr);
    pending:     u1;
    users:       usize;
    memory:      Memory;
}
```

one open device. serialize access and keep its address stable until close

tapes keep buffers across reset and reuse them for requests of equal precision and size, clearing each
with a fill command of zero first. buffers of a precision whose fill is unsupported are released on reset

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | backend-owned state |
| `supports` | `fun(ptr, Operation, DType) u1` | capability query for an operation and output precision |
| `allocate` | `fun(ptr, *std.allocator.Allocator, *Buffer) u1` | create zeroed storage, drawing any metadata from the given allocator, which outlives the buffer |
| `release` | `fun(ptr, *Buffer)` | destroy a buffer and return its metadata once no submitted command can still use it |
| `transfer` | `fun(ptr, *Buffer, usize, ptr, usize, u1) u1` | host transfer at a byte offset ordered after submitted commands, upload when the last argument is one |
| `dispatch` | `fun(ptr, *Command) u1` | submit a validated command, retaining only its buffers |
| `synchronize` | `fun(ptr) u1` | wait for outstanding commands, nil for synchronous execution |
| `close` | `fun(ptr)` | release the device context after all tapes have detached |
| `pending` | `u1` | whether synchronization is required before host access |
| `users` | `usize` | number of tapes attached to the device |
| `memory` | `Memory` | aggregate buffer usage across attached tapes |

### Driver

```mach
pub rec Driver {
    context:   ptr;
    enumerate: fun(ptr) usize;
    open:      fun(ptr, usize, *Device) u1;
}
```

application-supplied factory, independent of the device lifetime

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | borrowed configuration needed during enumeration and open |
| `enumerate` | `fun(ptr) usize` | count available adapters |
| `open` | `fun(ptr, usize, *Device) u1` | initialize one device by zero-based index and clean up partial failure |

## Functions

### rowwise

```mach
pub fun rowwise(op: Operation) u1
```

whether an operation consumes complete dense rows of width inner

| Parameter | |
| :--- | :--- |
| `op` | requested operation |
| **returns** | one for normalization and sparse cross-entropy kernels |

### activation_gradient

```mach
pub fun activation_gradient(op: Operation) u1
```

identify activation kernels that read an incoming gradient as their second operand

| Parameter | |
| :--- | :--- |
| `op` | requested operation |
| **returns** | one for a fused activation backward pass |

### packed

```mach
pub fun packed(op: Operation) u1
```

identify products whose second operand holds packed weights

| Parameter | |
| :--- | :--- |
| `op` | requested operation |
| **returns** | one for q4 and q8 |

### floating_only

```mach
pub fun floating_only(op: Operation) u1
```

whether a kernel requires floating-point storage for its output

| Parameter | |
| :--- | :--- |
| `op` | requested operation |
| **returns** | true for the fused floating-point activations, row operations and packed products |

### reset_peaks

```mach
pub fun reset_peaks(m: *Memory)
```

begin a new measurement window without changing the buffers

| Parameter | |
| :--- | :--- |
| `m` | device or tape counters |

### size

```mach
pub fun size(dtype: DType) usize
```

bytes per element of a representation

| Parameter | |
| :--- | :--- |
| `dtype` | element representation |
| **returns** | element size in bytes |

### real

```mach
pub fun real(dtype: DType) u1
```

whether a representation holds real numbers

| Parameter | |
| :--- | :--- |
| `dtype` | element representation |
| **returns** | zero for integer representations |

### accumulation

```mach
pub fun accumulation(dtype: DType) DType
```

precision for persistent gradients, master weights and optimizer arithmetic

| Parameter | |
| :--- | :--- |
| `dtype` | model storage precision |
| **returns** | single for either 16-bit format, otherwise the original precision |

### load

```mach
pub fun load(dtype: DType, data: ptr, index: usize) f64
```

decode one element of host-visible storage

| Parameter | |
| :--- | :--- |
| `dtype` | element representation |
| `data` | first element of the storage |
| `index` | element index |
| **returns** | value widened to binary64 |

### store

```mach
pub fun store(dtype: DType, data: ptr, index: usize, value: f64)
```

encode one element of host-visible storage, rounding to the representation

| Parameter | |
| :--- | :--- |
| `dtype` | element representation |
| `data` | first element of the storage |
| `index` | element index |
| `value` | value to store, truncated toward zero for integers |

### recode

```mach
pub fun recode(to: DType, out: ptr, from: DType, data: ptr, n: usize)
```

convert aligned elements from one representation to another, rounding as store does

| Parameter | |
| :--- | :--- |
| `to` | representation of the destination |
| `out` | first destination element |
| `from` | representation of the source |
| `data` | first source element, not overlapping the destination |
| `n` | element count |

### command

```mach
pub fun command(op: Operation) Command
```

a command for one operation with unit scale that overwrites its output

| Parameter | |
| :--- | :--- |
| `op` | requested operation |
| **returns** | command whose views and extents the caller fills in |

### count

```mach
pub fun count(c: *Command) usize
```

number of output elements a command addresses

| Parameter | |
| :--- | :--- |
| `c` | command with filled extents |
| **returns** | product of the extents |

### sync

```mach
pub fun sync(d: *Device) u1
```

wait for all outstanding operations on a device

| Parameter | |
| :--- | :--- |
| `d` | live device |
| **returns** | one on completion, zero on device failure |

### close

```mach
pub fun close(d: *Device) u1
```

release an idle device, refusing to invalidate live tapes

| Parameter | |
| :--- | :--- |
| `d` | device opened through a driver |
| **returns** | one when released, zero if still in use or synchronization failed |

### tap

```mach
pub fun tap(c: *Command, r: usize, k: usize) Command
```

expand a window command into the copy for one tap

| Parameter | |
| :--- | :--- |
| `c` | window command |
| `r` | tap row |
| `k` | tap column |
| **returns** | copy with the tap offsets applied |

### submit

```mach
pub fun submit(c: *Command) u1
```

enqueue a command only when every operand resides on the destination device

| Parameter | |
| :--- | :--- |
| `c` | operation with validated extents and offsets |
| **returns** | one on submission, zero for unavailable operations, foreign buffers or dispatch failure |

### transfer

```mach
pub fun transfer(buffer: *Buffer, offset: usize, host: ptr, size: usize, upload: u1) u1
```

copy a byte range between host memory and a device allocation in submission order

| Parameter | |
| :--- | :--- |
| `buffer` | live allocation |
| `offset` | first byte of the device range |
| `host` | readable source, free to reuse on return, or writable destination |
| `size` | byte count |
| `upload` | one for host to device after every submitted command, zero to read once they complete |
| **returns** | one on success, zero on invalid range or transfer failure |

