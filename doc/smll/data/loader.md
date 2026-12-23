[smll](../README.md) / [data](README.md) / **loader**

# smll.data.loader

shuffled mini-batches assembled by worker threads ahead of one consumer. batch content and order depend only on the seed and epoch

Source: [`src/data/loader.mach`](../../../src/data/loader.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Targets`](#targets) | `tag` | how targets reach the tape |
| [`Options`](#options) | `rec` | loader settings |
| [`Error`](#error) | `tag` | reason a loader could not start |
| [`Failure`](#failure) | `tag` | reason a batch could not be delivered |
| [`Batch`](#batch) | `rec` | tensors of one batch on the consumer's tape |
| [`Step`](#step) | `tag` | outcome of asking for the next batch |
| [`Loader`](#loader) | `rec` | batch pipeline over a dataset |

| Functions | |
| :--- | :--- |
| [`init`](#init) | allocate staging and start the workers |
| [`dnit`](#dnit) | stop the workers after their current batch and release every buffer |
| [`batches`](#batches) | number of batches in every epoch |
| [`layout`](#layout) | shape of each example after the transforms |
| [`begin`](#begin) | start an epoch, discarding batches prepared for the previous one |
| [`next`](#next) | upload the next batch of the epoch to a tape on any device |

---

## Types

### Targets

```mach
pub tag Targets: u8 {
    real;
    index;
}
```

how targets reach the tape

| Case | Payload | |
| :--- | :--- | :--- |
| `real` |  | values in the tape precision |
| `index` |  | int32 class indices for cross-entropy, gathers and embeddings |

### Options

```mach
pub rec Options {
    batch:   usize;
    workers: usize;
    depth:   usize;
    seed:    u64;
    shuffle: u1;
    partial: u1;
    targets: Targets;
}
```

loader settings

| Field | Type | |
| :--- | :--- | :--- |
| `batch` | `usize` | positive examples per batch |
| `workers` | `usize` | threads preparing batches, zero to prepare each batch on the consumer |
| `depth` | `usize` | batches prepared ahead of the consumer, positive with workers |
| `seed` | `u64` | run seed for the order and every transform stream |
| `shuffle` | `u1` | draw a new order every epoch, otherwise dataset order |
| `partial` | `u1` | keep a final batch smaller than batch |
| `targets` | `Targets` | target representation on the tape |

### Error

```mach
pub tag Error: u8 {
    configuration;
    layout;
    allocation;
    thread;
}
```

reason a loader could not start

| Case | Payload | |
| :--- | :--- | :--- |
| `configuration` |  | invalid options or an empty dataset |
| `layout` |  | a transform rejected its input or the staging sizes overflow |
| `allocation` |  | staging could not be allocated |
| `thread` |  | a worker could not be started |

### Failure

```mach
pub tag Failure: u8 {
    dataset;
    target;
    tape;
}
```

reason a batch could not be delivered

| Case | Payload | |
| :--- | :--- | :--- |
| `dataset` |  | an example failed to load or transform, ending the epoch |
| `target` |  | an index target is not an integer in the int32 range, ending the epoch |
| `tape` |  | allocation or upload failed on the tape, the batch is kept for a retry after reset |

### Batch

```mach
pub rec Batch {
    features: *Tensor;
    targets:  *Tensor;
    count:    usize;
}
```

tensors of one batch on the consumer's tape

| Field | Type | |
| :--- | :--- | :--- |
| `features` | `*Tensor` | dense [count, features...] in the tape precision |
| `targets` | `*Tensor` | dense [count, target...] as real or int32 values |
| `count` | `usize` | examples in the batch |

### Step

```mach
pub tag Step: u8 {
    failed: Failure;
    done;
    batch: Batch;
}
```

outcome of asking for the next batch

| Case | Payload | |
| :--- | :--- | :--- |
| `failed` | `Failure` | no batch, with the reason |
| `done` |  | the epoch has no more batches |
| `batch` | `Batch` | the next batch in order |

### Loader

```mach
pub rec Loader {
    alloc:    std.allocator.Allocator;
    dataset:  Dataset;
    stages:   *Transform;
    count:    usize;
    layouts:  *Layout;
    options:  Options;
    width:    usize;
    depth:    usize;
    buffer:   Layout;
    order:    *usize;
    slots:    *Slot;
    staging:  *f64;
    workers:  *Worker;
    buffers:  *f64;
    scratch:  *u8;
    lock:     Mutex;
    ready:    Condition;
    space:    Condition;
    epoch:    u64;
    total:    usize;
    claimed:  usize;
    consumed: usize;
    filling:  usize;
    started:  usize;
    stop:     u1;
}
```

batch pipeline over a dataset. keep its address stable and use it from one consumer thread

| Field | Type | |
| :--- | :--- | :--- |
| `alloc` | `std.allocator.Allocator` | allocator owning every buffer |
| `dataset` | `Dataset` | borrowed source |
| `stages` | `*Transform` | borrowed transforms applied to each example in order |
| `count` | `usize` | number of stages |
| `layouts` | `*Layout` | owned layouts before and after each stage |
| `options` | `Options` | settings fixed at init |
| `width` | `usize` | values per output example's features |
| `depth` | `usize` | values per output example's target |
| `buffer` | `Layout` | widest example between stages |
| `order` | `*usize` | owned example order of the current epoch |
| `slots` | `*Slot` | owned ring of depth staging batches |
| `staging` | `*f64` | owned values behind every slot |
| `workers` | `*Worker` | owned worker states, one for the consumer without threads |
| `buffers` | `*f64` | owned pipeline buffers of every worker |
| `scratch` | `*u8` | owned dataset scratch of every worker |
| `lock` | `Mutex` | guards the counters, states and stop flag |
| `ready` | `Condition` | signalled when a slot is filled |
| `space` | `Condition` | signalled when a slot frees or an epoch begins |
| `epoch` | `u64` | current epoch number |
| `total` | `usize` | batches claimable in the current epoch |
| `claimed` | `usize` | next batch a worker takes |
| `consumed` | `usize` | next batch the consumer takes |
| `filling` | `usize` | slots being filled outside the lock |
| `started` | `usize` | running worker threads |
| `stop` | `u1` | set once to end the workers |

## Functions

### init

```mach
pub fun init(l: *Loader, a: *std.allocator.Allocator, d: Dataset, stages: *Transform, n: usize, options: Options) err[Error]
```

allocate staging and start the workers. call begin before the first batch and release with dnit

| Parameter | |
| :--- | :--- |
| `l` | destination at a stable address |
| `a` | allocator whose backing outlives the loader |
| `d` | dataset view that outlives the loader |
| `stages` | n transforms that outlive the loader, nil for none |
| `n` | number of transforms |
| `options` | loader settings |
| **returns** | the reason with nothing retained on failure |

### dnit

```mach
pub fun dnit(l: *Loader)
```

stop the workers after their current batch and release every buffer

| Parameter | |
| :--- | :--- |
| `l` | loader from init, at any point of an epoch |

### batches

```mach
pub fun batches(l: *Loader) usize
```

number of batches in every epoch

| Parameter | |
| :--- | :--- |
| `l` | loader from init |
| **returns** | full batches, plus one partial batch when kept |

### layout

```mach
pub fun layout(l: *Loader) Layout
```

shape of each example after the transforms

| Parameter | |
| :--- | :--- |
| `l` | loader from init |
| **returns** | layout of the uploaded features and targets per example |

### begin

```mach
pub fun begin(l: *Loader, epoch: u64)
```

start an epoch, discarding batches prepared for the previous one

| Parameter | |
| :--- | :--- |
| `l` | loader from init |
| `epoch` | epoch number selecting the order and transform streams |

### next

```mach
pub fun next(l: *Loader, t: *Tape) Step
```

upload the next batch of the epoch to a tape on any device

| Parameter | |
| :--- | :--- |
| `l` | loader with a begun epoch |
| `t` | consumer tape receiving the batch tensors |
| **returns** | the batch, the end of the epoch, or the failure |

