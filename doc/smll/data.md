[smll](README.md) / **data**

# smll.data

datasets as indexed example sources, their views, index batches and differentiable row selection. keep the epoch tape alive while iterating batches

Source: [`src/data.mach`](../../src/data.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Shape`](#shape) | `rec` | dimensions of one example's features or target |
| [`Layout`](#layout) | `rec` | shapes shared by every example of a dataset |
| [`Example`](#example) | `rec` | caller buffers receiving one example in row-major order |
| [`Dataset`](#dataset) | `rec` | indexed example source |
| [`Error`](#error) | `tag` | reason a dataset could not be built |
| [`Arrays`](#arrays) | `rec` | borrowed host arrays holding every example back to back |
| [`Subset`](#subset) | `rec` | examples of a parent chosen by an owned index list |
| [`Concat`](#concat) | `rec` | examples of several datasets with one layout, in part order |
| [`Batches`](#batches) | `rec` | one epoch of indices drawn without replacement |
| [`Batch`](#batch) | `rec` | borrowed row indices for one batch |

| Functions | |
| :--- | :--- |
| [`shape`](#shape-1) | build a shape from dimensions |
| [`size`](#size) | number of values in a shape |
| [`valid`](#valid) | whether a shape fits a batch tensor |
| [`same`](#same) | whether two shapes have the same axes |
| [`fill`](#fill) | read one example with a bounds check |
| [`arrays`](#arrays-1) | view host arrays as a dataset |
| [`subset`](#subset-1) | select examples of a parent by position, repeats allowed |
| [`subset_dnit`](#subset_dnit) | release the index list of a subset |
| [`concat`](#concat-1) | join datasets of one layout end to end |
| [`concat_dnit`](#concat_dnit) | release the part list of a concatenation |
| [`batches`](#batches-1) | create an epoch with optional shuffling |
| [`next`](#next) | advance to the next batch including a partial final batch |
| [`gather`](#gather) | copy matrix rows for a batch and sum gradients of repeated indices on the tape's device |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `MAX_VALUES` | `usize` | `~(0::usize) / $size_of(f64)` | maximum number of f64 values addressable in a host example or batch |
| `EXAMPLE_RANK` | `usize` | `T.MAX_RANK - 1` | most axes of one example's features or target, leaving one for the batch |

## Types

### Shape

```mach
pub rec Shape {
    rank: usize;
    dims: [EXAMPLE_RANK]usize;
}
```

dimensions of one example's features or target

| Field | Type | |
| :--- | :--- | :--- |
| `rank` | `usize` | number of axes, zero for a scalar |
| `dims` | `[EXAMPLE_RANK]usize` | positive size along each of the first rank axes |

### Layout

```mach
pub rec Layout {
    features: Shape;
    target:   Shape;
}
```

shapes shared by every example of a dataset

| Field | Type | |
| :--- | :--- | :--- |
| `features` | `Shape` | shape of the input values |
| `target` | `Shape` | shape of the expected output, rank zero for a class index or scalar |

### Example

```mach
pub rec Example {
    features: *f64;
    target:   *f64;
}
```

caller buffers receiving one example in row-major order

| Field | Type | |
| :--- | :--- | :--- |
| `features` | `*f64` | room for the feature count of the layout |
| `target` | `*f64` | room for the target count of the layout |

### Dataset

```mach
pub rec Dataset {
    context: ptr;
    count:   usize;
    layout:  Layout;
    scratch: usize;
    fill:    fun(ptr, usize, Example, *u8) u1;
}
```

indexed example source. fill must be safe to call from several threads at once for any indices

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | state borrowed by fill, kept at a stable address by its owner |
| `count` | `usize` | number of examples |
| `layout` | `Layout` | shapes of every example |
| `scratch` | `usize` | bytes of private working memory fill needs per call, zero for none |
| `fill` | `fun(ptr, usize, Example, *u8) u1` | write example index into the buffers using scratch, returning zero on a read or decode failure |

### Error

```mach
pub tag Error: u8 {
    layout;
    bounds;
    allocation;
}
```

reason a dataset could not be built

| Case | Payload | |
| :--- | :--- | :--- |
| `layout` |  | invalid shape or parts with different layouts |
| `bounds` |  | empty selection or an index outside the source |
| `allocation` |  | owned storage could not be allocated |

### Arrays

```mach
pub rec Arrays {
    dataset:  Dataset;
    features: *f64;
    targets:  *f64;
    width:    usize;
    depth:    usize;
}
```

borrowed host arrays holding every example back to back

| Field | Type | |
| :--- | :--- | :--- |
| `dataset` | `Dataset` | view over these arrays |
| `features` | `*f64` | count times the feature size values |
| `targets` | `*f64` | count times the target size values |
| `width` | `usize` | values per example's features |
| `depth` | `usize` | values per example's target |

### Subset

```mach
pub rec Subset {
    dataset: Dataset;
    parent:  Dataset;
    indices: *usize;
    alloc:   std.allocator.Allocator;
}
```

examples of a parent chosen by an owned index list

| Field | Type | |
| :--- | :--- | :--- |
| `dataset` | `Dataset` | view over the selection |
| `parent` | `Dataset` | borrowed source that outlives the subset |
| `indices` | `*usize` | owned positions in the parent |
| `alloc` | `std.allocator.Allocator` | allocator that owns indices |

### Concat

```mach
pub rec Concat {
    dataset: Dataset;
    parts:   *Dataset;
    ends:    *usize;
    count:   usize;
    alloc:   std.allocator.Allocator;
}
```

examples of several datasets with one layout, in part order

| Field | Type | |
| :--- | :--- | :--- |
| `dataset` | `Dataset` | view over every part |
| `parts` | `*Dataset` | owned copies of the borrowed part views |
| `ends` | `*usize` | owned running example totals, one per part |
| `count` | `usize` | number of parts |
| `alloc` | `std.allocator.Allocator` | allocator that owns parts and ends |

### Batches

```mach
pub rec Batches {
    order:  *usize;
    count:  usize;
    width:  usize;
    cursor: usize;
}
```

one epoch of indices drawn without replacement

| Field | Type | |
| :--- | :--- | :--- |
| `order` | `*usize` | epoch-owned order of row indices |
| `count` | `usize` | total rows |
| `width` | `usize` | maximum rows per batch |
| `cursor` | `usize` | index of the next unread row |

### Batch

```mach
pub rec Batch {
    indices: *usize;
    count:   usize;
}
```

borrowed row indices for one batch

| Field | Type | |
| :--- | :--- | :--- |
| `indices` | `*usize` | pointer to count indices |
| `count` | `usize` | batch size, zero at end of iteration |

## Functions

### shape

```mach
pub fun shape(dims: *usize, rank: usize) Shape
```

build a shape from dimensions

| Parameter | |
| :--- | :--- |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of axes up to EXAMPLE_RANK |
| **returns** | shape, checked by valid when used |

### size

```mach
pub fun size(s: Shape) usize
```

number of values in a shape

| Parameter | |
| :--- | :--- |
| `s` | valid shape |
| **returns** | product of dimensions, one for a scalar |

### valid

```mach
pub fun valid(s: Shape) u1
```

whether a shape fits a batch tensor

| Parameter | |
| :--- | :--- |
| `s` | shape to check |
| **returns** | one for a scalar or a shape whose positive dimensions fit a host buffer |

### same

```mach
pub fun same(a: Shape, b: Shape) u1
```

whether two shapes have the same axes

| Parameter | |
| :--- | :--- |
| `a` | first shape |
| `b` | second shape |
| **returns** | one for equal rank and dimensions |

### fill

```mach
pub fun fill(d: *Dataset, index: usize, example: Example, scratch: *u8) u1
```

read one example with a bounds check

| Parameter | |
| :--- | :--- |
| `d` | dataset |
| `index` | example position |
| `example` | buffers sized for the layout |
| `scratch` | at least d.scratch writable bytes, nil when that is zero |
| **returns** | one on success, zero for an index outside the dataset or a failed read |

### arrays

```mach
pub fun arrays(a: *Arrays, features: *f64, targets: *f64, count: usize, layout: Layout) err[Error]
```

view host arrays as a dataset. keep the record and arrays alive and unchanged while it is used

| Parameter | |
| :--- | :--- |
| `a` | destination at a stable address |
| `features` | count times the feature size values |
| `targets` | count times the target size values |
| `count` | number of examples |
| `layout` | shapes of each example |
| **returns** | layout error for an invalid shape or bounds error for absent or oversized arrays |

### subset

```mach
pub fun subset(s: *Subset, a: *std.allocator.Allocator, parent: Dataset, indices: *usize, n: usize) err[Error]
```

select examples of a parent by position, repeats allowed. release with subset_dnit

| Parameter | |
| :--- | :--- |
| `s` | destination at a stable address |
| `a` | allocator whose backing outlives the subset |
| `parent` | source view that outlives the subset |
| `indices` | n positions below parent.count, copied |
| `n` | positive number of selected examples |
| **returns** | bounds or allocation error with nothing retained |

### subset_dnit

```mach
pub fun subset_dnit(s: *Subset)
```

release the index list of a subset

| Parameter | |
| :--- | :--- |
| `s` | subset built by subset |

### concat

```mach
pub fun concat(c: *Concat, a: *std.allocator.Allocator, parts: *Dataset, n: usize) err[Error]
```

join datasets of one layout end to end. release with concat_dnit

| Parameter | |
| :--- | :--- |
| `c` | destination at a stable address |
| `a` | allocator whose backing outlives the concatenation |
| `parts` | n views that outlive the concatenation, copied |
| `n` | positive number of parts |
| **returns** | layout error for differing layouts, bounds for no examples, or allocation, with nothing retained |

### concat_dnit

```mach
pub fun concat_dnit(c: *Concat)
```

release the part list of a concatenation

| Parameter | |
| :--- | :--- |
| `c` | concatenation built by concat |

### batches

```mach
pub fun batches(t: *Tape, count: usize, width: usize, rng: *std.rand.Rng) Batches
```

create an epoch with optional shuffling

| Parameter | |
| :--- | :--- |
| `t` | epoch tape owning the indices |
| `count` | positive dataset size |
| `width` | positive maximum batch size |
| `rng` | random stream or nil for sequential order |
| **returns** | iterator or empty iterator on failure |

### next

```mach
pub fun next(b: *Batches) Batch
```

advance to the next batch including a partial final batch

| Parameter | |
| :--- | :--- |
| `b` | mutable epoch iterator |
| **returns** | borrowed batch with zero count at end |

### gather

```mach
pub fun gather(t: *Tape, x: *Tensor, batch: Batch) *Tensor
```

copy matrix rows for a batch and sum gradients of repeated indices on the tape's device

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | source matrix |
| `batch` | indices, copied to the device before returning |
| **returns** | matrix of selected rows or nil on failure |

