[smll](README.md) / **tensor**

# smll.tensor

tensor storage, zero-copy views, host access and operation recording. reset ends every borrow on a tape

Source: [`src/tensor.mach`](../../src/tensor.mach)

Uses types from [`smll.backend`](backend.md).

| Type | | |
| :--- | :--- | :--- |
| [`Error`](#error) | `tag` | first failure recorded by a tape |
| [`Autocast`](#autocast) | `tag` | precision policy for products on a single precision tape |
| [`Tape`](#tape) | `rec` | owns a single forward pass and its backward passes |
| [`Storage`](#storage) | `rec` | physical elements shared by all views of an allocation |
| [`Tensor`](#tensor) | `rec` | strided view of elements |
| [`Node`](#node) | `rec` | backward rule and saved inputs for one operation |
| [`Reads`](#reads) | `rec` | the tensors of an operation whose values its rule reads, in a pass that records its own graph as well |
| [`Mark`](#mark) | `rec` | a point in a pass, taken by mark, that rewind returns the tape's storage to |

| Functions | |
| :--- | :--- |
| [`product_dtype`](#product_dtype) | select the output precision for a matrix product |
| [`element_dtype`](#element_dtype) | select the output precision for an elementwise operation |
| [`init_with`](#init_with) | initialize a tape over a caller-supplied allocator |
| [`init`](#init) | initialize a page-backed tape on the default CPU device |
| [`place`](#place) | select placement before creating tensors |
| [`lease`](#lease) | open a lease: the storage of every tensor made on the tape from here on is handed back by reclaim, except what persist names |
| [`lend`](#lend) | let the open lease hand back the storage of one older tensor as well, unless persist names it |
| [`persist`](#persist) | keep the storage of a tensor that its tape's open lease would hand back past the reclaim |
| [`reclaim`](#reclaim) | close a lease, handing the storage taken under it back to the tape for reuse |
| [`drop`](#drop) | hand the storage of one tensor back to its tape for reuse |
| [`dnit`](#dnit) | release all tape allocations and invalidate its tensors |
| [`reset`](#reset) | discard tensors, bindings and errors for the next pass, keeping device buffers for reuse |
| [`reset_phase`](#reset_phase) | discard tensors, bindings and errors as reset does, without aging spare buffers |
| [`scratch`](#scratch) | obtain the reusable training scratch tape owned by t, creating it on first use |
| [`mark`](#mark-1) | remember the storage a tape holds, so rewind can hand back what later tensors take |
| [`rewind`](#rewind) | give up every tensor made since a mark except the tensors kept, handing its storage back to the tape for reuse |
| [`fail`](#fail) | retain the first error when an operation fails |
| [`name`](#name) | the name of a failure, for a message that reports why an operation returned nil |
| [`reserve`](#reserve) | allocate zeroed operation state until reset |
| [`valid`](#valid) | check ownership, earlier errors and that the values are there before using an input |
| [`zeros_as`](#zeros_as) | allocate dense zero-filled storage in row-major order with an explicit representation |
| [`blank_as`](#blank_as) | allocate dense storage in row-major order whose values are unspecified until written |
| [`blank`](#blank) | allocate dense storage in the tape precision whose values are unspecified until written |
| [`zeros`](#zeros) | allocate dense zero-filled storage in the tape precision |
| [`matrix`](#matrix) | allocate a dense zero-filled matrix |
| [`from`](#from) | copy row-major values into a dense tensor with one transfer |
| [`indices`](#indices) | copy indices into a dense int32 vector, for gathers and embeddings |
| [`scalar`](#scalar) | create a constant rank-zero tensor |
| [`position`](#position) | map a logical index to storage without bounds checks |
| [`dense`](#dense) | whether the tensor is its storage's dense row-major layout |
| [`read`](#read) | read one physical element |
| [`write`](#write) | write one physical element before exposing its tensor to a graph |
| [`upload`](#upload) | replace every value of a dense tensor from host values |
| [`unpack`](#unpack) | replace every value of a dense tensor from packed elements of any precision |
| [`direct_range`](#direct_range) | return a writable pointer to the host-mapped byte range [offset, offset + n) when the tensor is dense, host-mapped, and already stored in dtype; otherwise nil |
| [`unpack_range`](#unpack_range) | replace a contiguous range of a dense tensor from packed elements of any precision |
| [`download`](#download) | copy every logical value to the host in row-major order with a single transfer |
| [`download_rows`](#download_rows) | split the row-major values into equal rows and download them together, regardless of the tensor's axes |
| [`transfer`](#transfer) | copy logical values to another tape using its device and precision, detaching the source graph |
| [`assign`](#assign) | overwrite every value of a tensor with those of another, in its own device and precision |
| [`get`](#get) | read a logical element in row-major order |
| [`tracked`](#tracked) | check whether operations on a tensor record gradients |
| [`gradient_view`](#gradient_view) | view a gradient buffer in x's layout on x's tape, borrowing when it lives on another tape |
| [`gradient`](#gradient) | current gradient of a tensor in its own layout |
| [`record`](#record) | attach a reverse rule when the output tracks gradients |
| [`record_reading`](#record_reading) | attach a reverse rule that states whose values it reads |
| [`also_reads`](#also_reads) | state that the rule just recorded for y also reads x, which its context holds |
| [`settle`](#settle) | hand back what a rewind gave up and no rule older than one that has run reads |
| [`crossed`](#crossed) | what the rule of a product reads: each factor scales the gradient of the other |
| [`bind`](#bind) | borrow a dense persistent tensor once per tape and check its version before backward |
| [`begin_direct`](#begin_direct) | mark fresh tracked bound leaves with a stale owner pass and matching gradient precision to accumulate directly into their owning parameter gradients |
| [`link_bindings`](#link_bindings) | inherit direct-accumulation targets from an enclosing tape onto a recomputed checkpoint segment when gradient precisions match |
| [`direct`](#direct) | check whether x is a borrowed parameter currently targeting its owning gradient directly |
| [`direct_source`](#direct_source) | return the owning source parameter for a direct binding and report whether this pass already wrote it |
| [`mark_direct`](#mark_direct) | record that the current backward pass has written to x's direct target gradient |
| [`stage_direct`](#stage_direct) | borrow touched direct parameter gradients onto t without publishing them yet |
| [`commit_direct`](#commit_direct) | publish all touched direct parameter gradients and clear direct-binding state on t |
| [`abort_direct`](#abort_direct) | discard staged direct gradient references and clear direct-binding state without publishing |
| [`inherit_bindings`](#inherit_bindings) | retain parameter dependencies before discarding a checkpoint segment |
| [`draw_key`](#draw_key) | obtain one 64-bit pseudorandom key from rng, recording for checkpoints or replaying during recomputation |
| [`start_key_record`](#start_key_record) | enable key recording on a checkpoint scratch tape, inheriting active replay state from parent when nested |
| [`take_keys`](#take_keys) | materialize keys recorded on src into dst's arena and propagate them to dst when dst is recording forward |
| [`start_key_replay`](#start_key_replay) | prepare a checkpoint scratch tape to replay exact keys drawn during its forward pass |
| [`end_key_replay`](#end_key_replay) | finish key replay on t and verify the segment consumed the exact recorded key count |
| [`replay_bindings`](#replay_bindings) | pair recomputed bindings with the enclosing tape's forward bindings |
| [`each_binding`](#each_binding) | visit borrowed parameters in reverse binding order |
| [`fresh`](#fresh) | check every borrowed parameter still holds the version it was bound at |
| [`transpose`](#transpose) | swap two axes without copying values |
| [`slice`](#slice) | take a contiguous range along one axis |
| [`reshape`](#reshape) | reinterpret elements in row-major order without copying |
| [`strided`](#strided) | view equal-sized axes with repeated strides, for overlapping windows |
| [`sever`](#sever) | view a tensor through storage of its own that shares the values and never tracks a gradient |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `MAX_RANK` | `usize` | `S.MAX_RANK` | most axes a tensor may have, so iteration spaces fit fixed arrays |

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
    unloaded;
    released;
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
| `unloaded` |  | a parameter of a deferred model was used before a load filled it |
| `released` |  | the values of a tensor were read after its storage went back to the tape |

### Autocast

```mach
pub tag Autocast: u8 {
    native;
    half;
    bfloat;
}
```

precision policy for products on a single precision tape

| Case | Payload | |
| :--- | :--- | :--- |
| `native` |  | keep the tape precision |
| `half` |  | round product operands and results to binary16 |
| `bfloat` |  | round product operands and results to bfloat16 |

### Tape

```mach
pub rec Tape {
    pool:        std.allocator.arena.Arena;
    alloc:       std.allocator.Allocator;
    heap:        std.allocator.heap.Heap;
    keep:        std.allocator.Allocator;
    failure:     Error;
    dtype:       smll.backend.DType;
    device:      *smll.backend.Device;
    stores:      *Storage;
    made:        u64;
    guarded:     u64;
    spares:      [SPARE_BUCKETS]*Slot;
    reusing:     u1;
    allocations: usize;
    training:    u1;
    graph:       u1;
    loss_scale:  f64;
    consumed:    u1;
    pass:        u64;
    last:        *Node;
    bindings:    *Binding;
    retain:      u1;
    leasing:     u1;
    floor:       *Storage;
    held:        *Storage;
    lent:        *Storage;
    memory:      smll.backend.Memory;
    autocast:    Autocast;
    narrow:      u1;
    cycle:       u64;
    scratch:     *Tape;
    parent:      *Tape;
    key_record:  u1;
    key_replay:  u1;
    keys_head:   *KeyChunk;
    keys_tail:   *KeyChunk;
    keys_count:  usize;
    replay_keys: *u64;
    replay_len:  usize;
    replay_pos:  usize;
    replay_from: *Tape;
}
```

owns a single forward pass and its backward passes. keep its address stable

each pass takes a spare of matching precision and size class before asking the device for a new buffer.
reset releases spares unused for a whole cycle. a cycle is one pass unless reset_phase divides it into phases

| Field | Type | |
| :--- | :--- | :--- |
| `pool` | `std.allocator.arena.Arena` | arena holding all temporary allocations |
| `alloc` | `std.allocator.Allocator` | allocator backed by pool |
| `heap` | `std.allocator.heap.Heap` | storage for buffer records and device metadata, which outlive a reset |
| `keep` | `std.allocator.Allocator` | allocator backed by heap |
| `failure` | `Error` | first failure, cleared by reset |
| `dtype` | `smll.backend.DType` | storage precision for newly allocated tensors |
| `device` | `*smll.backend.Device` | placement selected before the first allocation |
| `stores` | `*Storage` | list of storage recycled on reset, newest first, with what was released since |
| `made` | `u64` | storage made since the last reset, which numbers it |
| `guarded` | `u64` | number of the newest storage that a rule stating no reads may need, zero when there is none |
| `spares` | `[SPARE_BUCKETS]*Slot` | buffer slots awaiting reuse, hashed by capacity class |
| `reusing` | `u1` | whether a reset has happened, after which new buffers are sized to their capacity class |
| `allocations` | `usize` | buffers ever requested from the device, the measure of reuse |
| `training` | `u1` | whether new tensors can track gradients and record operations |
| `graph` | `u1` | whether the running backward pass records its own operations |
| `loss_scale` | `f64` | seed multiplier of the current backward pass, removed when merging parameter gradients |
| `consumed` | `u1` | whether backward has run |
| `pass` | `u64` | generation of the gradients that are currently valid |
| `last` | `*Node` | newest operation in reverse order |
| `bindings` | `*Binding` | borrowed parameters and their versions |
| `retain` | `u1` | set to keep the gradient of every intermediate result after backward, which otherwise hands each one back as soon as the rules that read it have run |
| `leasing` | `u1` | whether a lease is open |
| `floor` | `*Storage` | newest storage when the open lease began |
| `held` | `*Storage` | storage made under the open lease that outlives it |
| `lent` | `*Storage` | older storage that the open lease hands back too, nil for none |
| `memory` | `smll.backend.Memory` | device buffer usage including spares |
| `autocast` | `Autocast` | forward product precision, preserved across reset |
| `narrow` | `u1` | whether elementwise operations stay in the autocast product precision, cleared by reset |
| `cycle` | `u64` | spare-aging generation incremented only on outer reset, preserved across checkpoint segments |
| `scratch` | `*Tape` | reusable training scratch tape owned on keep, nil until first use |
| `parent` | `*Tape` | enclosing tape when this tape is a scratch sub-tape, nil otherwise |

### Storage

```mach
pub rec Storage {
    buffer:    *smll.backend.Buffer;
    slot:      *Slot;
    grad:      *Tensor;
    pass:      u64;
    exclusive: u1;
    tracked:   u1;
    root:      *Tensor;
    version:   u64;
    tracking:  u64;
    owner:     *Tensor;
    unloaded:  u1;
    maker:     *Node;
    next:      *Storage;
    number:    u64;
    reader:    *Node;
    beside:    *Storage;
    given:     u1;
    released:  u1;
    severed:   *Storage;
    narrow:    *Tensor;
    narrowed:  u64;
    binding:   *Binding;
}
```

physical elements shared by all views of an allocation

| Field | Type | |
| :--- | :--- | :--- |
| `buffer` | `*smll.backend.Buffer` | borrowed device allocation shared across views, one that refuses every command once released |
| `slot` | `*Slot` | owning tape slot while live, nil when released, severed or borrowed |
| `grad` | `*Tensor` | dense adjoint shaped like root, valid only while pass matches the root tape |
| `pass` | `u64` | generation in which grad was last written |
| `exclusive` | `u1` | whether grad is a private buffer that in-place accumulation may overwrite |
| `tracked` | `u1` | whether operations on this storage record gradients |
| `root` | `*Tensor` | local dense tensor, shared by views |
| `version` | `u64` | incremented when values change |
| `tracking` | `u64` | incremented when gradient tracking changes, independent of value writes |
| `owner` | `*Tensor` | original dense tensor, nil for borrowed storage |
| `unloaded` | `u1` | whether the values are unspecified until a load fills a deferred model |
| `maker` | `*Node` | first rule recorded with this storage as its output, nil for a leaf. every rule that reads the storage is newer, so once backward has run the maker nothing needs the storage's gradient |
| `next` | `*Storage` | next older storage of the tape |
| `number` | `u64` | position among the storage its tape made since the last reset, zero for borrowed storage |
| `reader` | `*Node` | oldest recorded rule that reads the values and so the last one to run, nil when none does |
| `beside` | `*Storage` | next storage with the same reader |
| `given` | `u1` | whether a rewind gave the values up, so that they go once the reader has run |
| `released` | `u1` | whether the values are gone, their buffer being back with the tape |
| `severed` | `*Storage` | storage records that share the buffer without its gradient, and are released with it |
| `narrow` | `*Tensor` | root in the autocast precision, kept for the products that read it, nil when none is kept |
| `narrowed` | `u64` | writes of the buffer when narrow was made |
| `binding` | `*Binding` | owning binding record for a borrowed parameter, nil otherwise |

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

strided view of elements. all pointers expire on tape reset or destruction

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
    prev:    *Node;
    output:  *Tensor;
    left:    *Tensor;
    right:   *Tensor;
    context: ptr;
    pull:    fun(*Node);
    last:    *Storage;
}
```

backward rule and saved inputs for one operation

| Field | Type | |
| :--- | :--- | :--- |
| `prev` | `*Node` | next older operation |
| `output` | `*Tensor` | dense result whose gradient drives the rule |
| `left` | `*Tensor` | first input |
| `right` | `*Tensor` | optional second input |
| `context` | `ptr` | operation state valid through backward |
| `pull` | `fun(*Node)` | rule adding input gradients with tensor operations, so it runs on any device and differentiates again |
| `last` | `*Storage` | storage no older rule reads, linked through beside |

### Reads

```mach
pub rec Reads {
    left:   u1;
    right:  u1;
    output: u1;
}
```

the tensors of an operation whose values its rule reads, in a pass that records its own graph as well

a rule that needs only the shape or the gradient of a tensor does not read it

| Field | Type | |
| :--- | :--- | :--- |
| `left` | `u1` | first input |
| `right` | `u1` | second input |
| `output` | `u1` | result |

### Mark

```mach
pub rec Mark {
    newest: *Storage;
    pass:   u64;
}
```

a point in a pass, taken by mark, that rewind returns the tape's storage to

| Field | Type | |
| :--- | :--- | :--- |
| `newest` | `*Storage` | newest storage of the tape when the mark was taken |
| `pass` | `u64` | pass the mark belongs to |

## Functions

### product_dtype

```mach
pub fun product_dtype(t: *Tape) smll.backend.DType
```

select the output precision for a matrix product

| Parameter | |
| :--- | :--- |
| `t` | tape running a forward or reverse pass |
| **returns** | requested narrow type during single precision forward, otherwise the tape precision |

### element_dtype

```mach
pub fun element_dtype(t: *Tape) smll.backend.DType
```

select the output precision for an elementwise operation

| Parameter | |
| :--- | :--- |
| `t` | tape running a forward or reverse pass |
| **returns** | product precision when t.narrow is set during forward autocast, otherwise the tape precision |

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

initialize a page-backed tape on the default CPU device. tapes on different threads may use the default device
concurrently, while an opened device serves one caller at a time

| Parameter | |
| :--- | :--- |
| `t` | uninitialized destination |
| `training` | enable gradient recording |
| **returns** | one on success, zero on allocation failure |

### place

```mach
pub fun place(t: *Tape, d: *smll.backend.Device) u1
```

select placement before creating tensors. the device must remain open until tape destruction

| Parameter | |
| :--- | :--- |
| `t` | initialized empty tape |
| `d` | live device or the built-in CPU |
| **returns** | one on success, zero without changing placement on failure |

### lease

```mach
pub fun lease(t: *Tape)
```

open a lease: the storage of every tensor made on the tape from here on is handed back by reclaim, except what
persist names. backward leases the tape around each rule, whose intermediates nothing reads afterwards

| Parameter | |
| :--- | :--- |
| `t` | tape with no lease open |

### lend

```mach
pub fun lend(x: *Tensor)
```

let the open lease hand back the storage of one older tensor as well, unless persist names it. backward lends the
gradient of a rule's output to the lease around the rule

| Parameter | |
| :--- | :--- |
| `x` | dense tensor made on the tape before its open lease |

### persist

```mach
pub fun persist(x: *Tensor) u1
```

keep the storage of a tensor that its tape's open lease would hand back past the reclaim

| Parameter | |
| :--- | :--- |
| `x` | dense tensor |
| **returns** | one when the storage was the lease's and outlives it now, zero without a lease or for any other tensor |

### reclaim

```mach
pub fun reclaim(t: *Tape)
```

close a lease, handing the storage taken under it back to the tape for reuse. reading the tensors it stored fails
afterwards. without a lease it does nothing

| Parameter | |
| :--- | :--- |
| `t` | tape |

### drop

```mach
pub fun drop(x: *Tensor)
```

hand the storage of one tensor back to its tape for reuse. reading the tensor or a view of it fails afterwards

| Parameter | |
| :--- | :--- |
| `x` | dense tensor that owns its storage on a tape with no lease open |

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

discard tensors, bindings and errors for the next pass, keeping device buffers for reuse

ends the current cycle, releasing spares unused since the last reset. without evictions, reset does not
synchronize the device, so a failed command from the prior pass is reported on the next read or sync

| Parameter | |
| :--- | :--- |
| `t` | initialized tape whose values are no longer needed |

### reset_phase

```mach
pub fun reset_phase(t: *Tape)
```

discard tensors, bindings and errors as reset does, without aging spare buffers

use between phases of a bounded cycle with different working sets. call reset after the last phase
of every cycle or unused spares can accumulate. allocation pressure can still evict them at any time

| Parameter | |
| :--- | :--- |
| `t` | initialized tape whose values are no longer needed |

### scratch

```mach
pub fun scratch(t: *Tape) *Tape
```

obtain the reusable training scratch tape owned by t, creating it on first use

| Parameter | |
| :--- | :--- |
| `t` | enclosing tape |
| **returns** | scratch tape placed on t's device, or nil on allocation or placement failure |

### mark

```mach
pub fun mark(t: *Tape) Mark
```

remember the storage a tape holds, so rewind can hand back what later tensors take

| Parameter | |
| :--- | :--- |
| `t` | initialized tape |
| **returns** | mark valid until the tape is reset or rewound to an earlier mark |

### rewind

```mach
pub fun rewind(t: *Tape, m: Mark, keep: **Tensor, count: usize) u1
```

give up every tensor made since a mark except the tensors kept, handing its storage back to the tape for reuse

rewinding to one mark after every layer, keeping that layer's result, bounds what the pass holds. without a graph
that is the largest layer. on a training tape the values a recorded rule reads stay as well until backward has run
the last such rule, and everything made before a rule that states no reads until the tape is reset. reading a tensor
whose storage has gone, or a view of it, fails with a released error. a backward pass that records a graph gives
nothing up, and one on a tape with retain set keeps the values that rules read

| Parameter | |
| :--- | :--- |
| `t` | initialized tape |
| `m` | mark taken on this tape during the current pass |
| `keep` | pointer to count tensors whose storage survives, nil entries skipped, nil when count is zero |
| `count` | number of kept tensors |
| **returns** | one on success, zero with nothing released and the tape failed when the mark no longer stands |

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

### name

```mach
pub fun name(e: Error) *u8
```

the name of a failure, for a message that reports why an operation returned nil

| Parameter | |
| :--- | :--- |
| `e` | failure as a tape records it |
| **returns** | static lowercase name of the case, "ok" when there is none |

### reserve

```mach
pub fun reserve[T](t: *Tape, n: usize) *T
```

allocate zeroed operation state until reset

| Parameter | |
| :--- | :--- |
| `[T]` | element type |
| `t` | tape owning the result |
| `n` | positive element count |
| **returns** | storage or nil on failure |

### valid

```mach
pub fun valid(t: *Tape, x: *Tensor) u1
```

check ownership, earlier errors and that the values are there before using an input

| Parameter | |
| :--- | :--- |
| `t` | current tape |
| `x` | input tensor on this tape |
| **returns** | one if the tensor is usable on this tape |

### zeros_as

```mach
pub fun zeros_as(t: *Tape, dims: *usize, rank: usize, tracked: u1, dtype: smll.backend.DType) *Tensor
```

allocate dense zero-filled storage in row-major order with an explicit representation

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of dimensions |
| `tracked` | record gradients when training, ignored for integers |
| `dtype` | element representation |
| **returns** | new tensor or nil on failure |

### blank_as

```mach
pub fun blank_as(t: *Tape, dims: *usize, rank: usize, tracked: u1, dtype: smll.backend.DType) *Tensor
```

allocate dense storage in row-major order whose values are unspecified until written. only for a result
that the next command overwrites entirely, which spares clearing a reused buffer

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of dimensions |
| `tracked` | record gradients when training, ignored for integers |
| `dtype` | element representation |
| **returns** | new tensor or nil on failure |

### blank

```mach
pub fun blank(t: *Tape, dims: *usize, rank: usize, tracked: u1) *Tensor
```

allocate dense storage in the tape precision whose values are unspecified until written

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of dimensions |
| `tracked` | record gradients when training |
| **returns** | new tensor or nil on failure |

### zeros

```mach
pub fun zeros(t: *Tape, dims: *usize, rank: usize, tracked: u1) *Tensor
```

allocate dense zero-filled storage in the tape precision

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of dimensions |
| `tracked` | record gradients when training |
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
| `tracked` | record gradients when training |
| **returns** | matrix or nil on failure |

### from

```mach
pub fun from(t: *Tape, dims: *usize, rank: usize, values: *f64, n: usize, tracked: u1) *Tensor
```

copy row-major values into a dense tensor with one transfer

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of dimensions |
| `values` | pointer to n readable values |
| `n` | element count, equal to the product of dimensions |
| `tracked` | record gradients when training |
| **returns** | new tensor or nil on failure |

### indices

```mach
pub fun indices(t: *Tape, values: *usize, n: usize) *Tensor
```

copy indices into a dense int32 vector, for gathers and embeddings

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `values` | pointer to n readable indices below 2^31 |
| `n` | positive element count |
| **returns** | untracked index vector or nil on failure |

### scalar

```mach
pub fun scalar(t: *Tape, v: f64) *Tensor
```

create a constant rank-zero tensor

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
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

### dense

```mach
pub fun dense(x: *Tensor) u1
```

whether the tensor is its storage's dense row-major layout

| Parameter | |
| :--- | :--- |
| `x` | live tensor |
| **returns** | one for the root layout of the storage |

### read

```mach
pub fun read(x: *Tensor, p: usize) f64
```

read one physical element. use download for many elements on devices without a host mapping

| Parameter | |
| :--- | :--- |
| `x` | live tensor |
| `p` | physical index including the view offset |
| **returns** | value widened to f64 |

### write

```mach
pub fun write(x: *Tensor, p: usize, value: f64)
```

write one physical element before exposing its tensor to a graph

| Parameter | |
| :--- | :--- |
| `x` | destination tensor |
| `p` | valid physical index including the view offset |
| `value` | value rounded to the storage precision |

### upload

```mach
pub fun upload(x: *Tensor, values: *f64, n: usize) u1
```

replace every value of a dense tensor from host values

| Parameter | |
| :--- | :--- |
| `x` | tensor in its storage's root layout |
| `values` | pointer to n readable values in row-major order |
| `n` | element count of x |
| **returns** | one on success, zero with the error on the tensor's tape |

### unpack

```mach
pub fun unpack(x: *Tensor, dtype: smll.backend.DType, data: ptr, n: usize) u1
```

replace every value of a dense tensor from packed elements of any precision. elements in the tensor's own
precision move as bytes, and others convert a bounded stretch at a time, so a large file loads without a widened copy

| Parameter | |
| :--- | :--- |
| `x` | tensor in its storage's root layout |
| `dtype` | representation of the source elements |
| `data` | pointer to n readable elements in row-major order, at any alignment |
| `n` | element count of x |
| **returns** | one on success, zero with the error on the tensor's tape |

### direct_range

```mach
pub fun direct_range(x: *Tensor, offset: usize, dtype: smll.backend.DType, n: usize) *u8
```

return a writable pointer to the host-mapped byte range [offset, offset + n) when
the tensor is dense, host-mapped, and already stored in dtype; otherwise nil.
syncs the device and bumps store.version on success.

| Parameter | |
| :--- | :--- |
| `x` | dense destination tensor |
| `offset` | starting element index |
| `dtype` | expected storage precision |
| `n` | element count |
| **returns** | writable byte pointer on direct-read eligibility, or nil to fall back to unpack_range |

### unpack_range

```mach
pub fun unpack_range(x: *Tensor, offset: usize, dtype: smll.backend.DType, data: ptr, n: usize) u1
```

replace a contiguous range of a dense tensor from packed elements of any precision. elements in the tensor's own
precision move as bytes, and others convert a bounded stretch at a time, so a large file loads without a widened copy

| Parameter | |
| :--- | :--- |
| `x` | tensor in its storage's root layout |
| `offset` | first element index to replace |
| `dtype` | representation of the source elements |
| `data` | pointer to n readable elements in row-major order, at any alignment |
| `n` | element count to copy into x starting at offset |
| **returns** | one on success, zero with the error on the tensor's tape |

### download

```mach
pub fun download(x: *Tensor, out: *f64, n: usize) u1
```

copy every logical value to the host in row-major order with a single transfer

| Parameter | |
| :--- | :--- |
| `x` | live tensor in any layout |
| `out` | pointer to n writable values |
| `n` | element count of x |
| **returns** | one on success, zero with the error on the tensor's tape |

### download_rows

```mach
pub fun download_rows(x: *Tensor, out: **f64, rows: usize, width: usize) u1
```

split the row-major values into equal rows and download them together, regardless of the tensor's axes

| Parameter | |
| :--- | :--- |
| `x` | live tensor in any layout |
| `out` | rows pointers to separate writable buffers of width values each, valid until return |
| `rows` | positive number of destinations |
| `width` | positive number of values per destination, with rows times width equal to the element count of x |
| **returns** | one on success, zero with the error on the tensor's tape |

### transfer

```mach
pub fun transfer(t: *Tape, x: *Tensor, tracked: u1) *Tensor
```

copy logical values to another tape using its device and precision, detaching the source graph

copies on one device stay on that device, including strided views and precision changes

| Parameter | |
| :--- | :--- |
| `t` | receiving tape |
| `x` | live tensor on any device |
| `tracked` | request a new independent gradient leaf |
| **returns** | dense destination or nil on failure |

### assign

```mach
pub fun assign(y: *Tensor, x: *Tensor) u1
```

overwrite every value of a tensor with those of another, in its own device and precision. gradients do not follow

| Parameter | |
| :--- | :--- |
| `y` | dense tensor to fill, such as a parameter of a deferred model, which then counts as loaded |
| `x` | live tensor of the same shape on any device |
| **returns** | one on success, zero with the error on the tape of y |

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

check whether operations on a tensor record gradients

| Parameter | |
| :--- | :--- |
| `x` | tensor or nil |
| **returns** | one if the storage is tracked |

### gradient_view

```mach
pub fun gradient_view(x: *Tensor, grad: *Tensor) *Tensor
```

view a gradient buffer in x's layout on x's tape, borrowing when it lives on another tape

| Parameter | |
| :--- | :--- |
| `x` | live tensor defining the target tape and layout |
| `grad` | dense gradient tensor matching x's root shape |
| **returns** | gradient view on x's tape, or nil on invalid input or allocation failure |

### gradient

```mach
pub fun gradient(x: *Tensor) *Tensor
```

current gradient of a tensor in its own layout

| Parameter | |
| :--- | :--- |
| `x` | live tensor |
| **returns** | gradient view, or nil when no gradient reached the storage in the current pass |

### record

```mach
pub fun record(y: *Tensor, a: *Tensor, b: *Tensor, context: ptr, pull: fun(*Node)) *Tensor
```

attach a reverse rule when the output tracks gradients

the rule may read any tensor made before it, so rewind keeps them all. state what it reads through record_reading
to let the rest go

| Parameter | |
| :--- | :--- |
| `y` | fresh dense output |
| `a` | first input |
| `b` | optional second input |
| `context` | state valid until backward completes |
| `pull` | reverse rule that adds input gradients |
| **returns** | output or nil on failure |

### record_reading

```mach
pub fun record_reading(y: *Tensor, a: *Tensor, b: *Tensor, context: ptr, pull: fun(*Node), reads: Reads) *Tensor
```

attach a reverse rule that states whose values it reads. reading any other value during backward fails once a
rewind has given the tensor up

| Parameter | |
| :--- | :--- |
| `y` | fresh dense output |
| `a` | first input |
| `b` | optional second input |
| `context` | state valid until backward completes. name every tensor in it that the rule reads through also_reads |
| `pull` | reverse rule that adds input gradients |
| `reads` | which of y, a and b the rule reads, whether or not the backward pass records a graph |
| **returns** | output or nil on failure |

### also_reads

```mach
pub fun also_reads(y: *Tensor, x: *Tensor)
```

state that the rule just recorded for y also reads x, which its context holds

| Parameter | |
| :--- | :--- |
| `y` | output of the rule, or nil after a failure |
| `x` | tensor the rule reads, or nil for none |

### settle

```mach
pub fun settle(t: *Tape, node: *Node)
```

hand back what a rewind gave up and no rule older than one that has run reads

| Parameter | |
| :--- | :--- |
| `t` | tape in a backward pass that records no graph |
| `node` | rule that has run, or that no gradient reached |

### crossed

```mach
pub fun crossed(a: *Tensor, b: *Tensor) Reads
```

what the rule of a product reads: each factor scales the gradient of the other

| Parameter | |
| :--- | :--- |
| `a` | first factor |
| `b` | second factor |
| **returns** | the factors that a tracked gradient needs |

### bind

```mach
pub fun bind(t: *Tape, source: *Tensor) *Tensor
```

borrow a dense persistent tensor once per tape and check its version before backward

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `source` | original dense tensor that outlives this pass, tracked for parameters |
| **returns** | local tensor or nil on failure |

### begin_direct

```mach
pub fun begin_direct(t: *Tape)
```

mark fresh tracked bound leaves with a stale owner pass and matching gradient precision to accumulate directly into their owning parameter gradients

| Parameter | |
| :--- | :--- |
| `t` | training tape starting a backward pass |

### link_bindings

```mach
pub fun link_bindings(t: *Tape, segment: *Tape) u1
```

inherit direct-accumulation targets from an enclosing tape onto a recomputed checkpoint segment when gradient precisions match

| Parameter | |
| :--- | :--- |
| `t` | enclosing tape whose bindings were configured for direct accumulation |
| `segment` | recomputed segment tape about to run its backward sweep |
| **returns** | one if every segment binding belongs to t, zero with a configuration error on segment otherwise |

### direct

```mach
pub fun direct(x: *Tensor) u1
```

check whether x is a borrowed parameter currently targeting its owning gradient directly

| Parameter | |
| :--- | :--- |
| `x` | tensor or nil |
| **returns** | one when x's storage belongs to an active direct binding |

### direct_source

```mach
pub fun direct_source(x: *Tensor, touched: *u1) *Tensor
```

return the owning source parameter for a direct binding and report whether this pass already wrote it

| Parameter | |
| :--- | :--- |
| `x` | tensor or nil |
| `touched` | destination receiving one if the target gradient was already written in this pass |
| **returns** | owning source tensor, or nil when x is not directly bound or touched is nil |

### mark_direct

```mach
pub fun mark_direct(x: *Tensor)
```

record that the current backward pass has written to x's direct target gradient

| Parameter | |
| :--- | :--- |
| `x` | tensor belonging to a direct binding, or nil |

### stage_direct

```mach
pub fun stage_direct(t: *Tape) u1
```

borrow touched direct parameter gradients onto t without publishing them yet

| Parameter | |
| :--- | :--- |
| `t` | training tape whose backward sweep succeeded |
| **returns** | one on success, zero after aborting direct state and recording the error on t |

### commit_direct

```mach
pub fun commit_direct(t: *Tape)
```

publish all touched direct parameter gradients and clear direct-binding state on t

| Parameter | |
| :--- | :--- |
| `t` | training tape whose backward pass and merges succeeded |

### abort_direct

```mach
pub fun abort_direct(t: *Tape)
```

discard staged direct gradient references and clear direct-binding state without publishing

| Parameter | |
| :--- | :--- |
| `t` | training tape whose backward pass failed |

### inherit_bindings

```mach
pub fun inherit_bindings(t: *Tape, segment: *Tape) u1
```

retain parameter dependencies before discarding a checkpoint segment

| Parameter | |
| :--- | :--- |
| `t` | enclosing training tape |
| `segment` | completed forward pass on a temporary tape |
| **returns** | one if the segment is fresh and its sources are bound on t |

### draw_key

```mach
pub fun draw_key(t: *Tape, rng: *std.rand.Rng, out: *u64) u1
```

obtain one 64-bit pseudorandom key from rng, recording for checkpoints or replaying during recomputation

| Parameter | |
| :--- | :--- |
| `t` | active pass or checkpoint scratch tape |
| `rng` | caller random stream (not advanced during checkpoint recomputation) |
| `out` | destination receiving the drawn or replayed 64-bit key |
| **returns** | one on success, zero with Error.configuration or Error.allocation on t |

### start_key_record

```mach
pub fun start_key_record(t: *Tape, parent: *Tape)
```

enable key recording on a checkpoint scratch tape, inheriting active replay state from parent when nested

| Parameter | |
| :--- | :--- |
| `t` | checkpoint scratch tape about to run the segment |
| `parent` | enclosing tape that owns the checkpoint |

### take_keys

```mach
pub fun take_keys(dst: *Tape, src: *Tape, count: *usize) *u64
```

materialize keys recorded on src into dst's arena and propagate them to dst when dst is recording forward

| Parameter | |
| :--- | :--- |
| `dst` | enclosing tape that owns the Segment |
| `src` | scratch tape that ran the segment |
| `count` | receives the number of keys extracted |
| **returns** | array of count keys in dst's arena, or nil when zero keys were drawn or on allocation failure |

### start_key_replay

```mach
pub fun start_key_replay(t: *Tape, keys: *u64, count: usize)
```

prepare a checkpoint scratch tape to replay exact keys drawn during its forward pass

| Parameter | |
| :--- | :--- |
| `t` | checkpoint scratch tape |
| `keys` | recorded 64-bit keys |
| `count` | number of recorded keys |

### end_key_replay

```mach
pub fun end_key_replay(t: *Tape) u1
```

finish key replay on t and verify the segment consumed the exact recorded key count

| Parameter | |
| :--- | :--- |
| `t` | checkpoint scratch tape |
| **returns** | one when every recorded key was consumed cleanly |

### replay_bindings

```mach
pub fun replay_bindings(t: *Tape, segment: *Tape, visit: fun(*Tensor, *Tensor) u1) u1
```

pair recomputed bindings with the enclosing tape's forward bindings

| Parameter | |
| :--- | :--- |
| `t` | enclosing tape that inherited the segment dependencies |
| `segment` | completed recomputation |
| `visit` | receives the outer and inner local tensors, stopping at the first failure |
| **returns** | one if every replayed source belongs to the original pass and every visit succeeded |

### each_binding

```mach
pub fun each_binding(t: *Tape, visit: fun(*Tensor, *Tensor) u1) u1
```

visit borrowed parameters in reverse binding order

| Parameter | |
| :--- | :--- |
| `t` | tape whose bindings are visited |
| `visit` | called with the persistent source and its local tensor, stopping at the first zero |
| **returns** | one when every visit succeeded |

### fresh

```mach
pub fun fresh(t: *Tape) u1
```

check every borrowed parameter still holds the version it was bound at

| Parameter | |
| :--- | :--- |
| `t` | tape whose bindings are checked |
| **returns** | one when no source changed since binding |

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

reinterpret elements in row-major order without copying. axes may split freely, and axes that merge must lie
back to back in storage, as they do in a dense tensor. use ops.copy first for views where they do not

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of dimensions |
| **returns** | shared view or nil on failure |

### strided

```mach
pub fun strided(t: *Tape, x: *Tensor, dims: *usize, strides: *usize, rank: usize, offset: usize) *Tensor
```

view equal-sized axes with repeated strides, for overlapping windows. never write through the result

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `x` | input tensor on this tape |
| `dims` | pointer to rank positive extents |
| `strides` | pointer to rank element strides from the view offset |
| `rank` | number of axes |
| `offset` | element offset from the start of x's view |
| **returns** | shared view or nil on failure |

### sever

```mach
pub fun sever(t: *Tape, x: *Tensor) *Tensor
```

view a tensor through storage of its own that shares the values and never tracks a gradient

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `x` | input tensor on this tape |
| **returns** | untracked view of the same elements, released together with x, or nil on failure |

## Forwards

| Name | Kind | From | |
| :--- | :--- | :--- | :--- |
| `DType` | `tag` | [`smll.backend.DType`](backend.md#dtype) | representation of tensor elements in device storage |

