[smll](../README.md) / [data](README.md) / **transform**

# smll.data.transform

per-example transforms composed into pipelines. each stage reads one buffer and writes another, drawing randomness from the example's own stream

Source: [`src/data/transform.mach`](../../../src/data/transform.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Transform`](#transform) | `rec` | one stage of a pipeline |
| [`Normalize`](#normalize) | `rec` | subtract a mean and divide by a deviation, per channel along the first feature axis or for every value |
| [`Crop`](#crop) | `rec` | cut a random window from images zero-padded on every side of the last two axes |
| [`Flip`](#flip) | `rec` | mirror the last feature axis with a fixed probability |
| [`OneHot`](#onehot) | `rec` | expand a scalar class index target into a vector with a single one |

| Functions | |
| :--- | :--- |
| [`normalize`](#normalize-1) | create a normalization stage |
| [`crop`](#crop-1) | create a random padded crop stage |
| [`flip`](#flip-1) | create a horizontal flip stage |
| [`one_hot`](#one_hot) | create a one-hot target stage |
| [`stream`](#stream) | independent random stream of one example, the same for every run, thread and worker count |
| [`plan`](#plan) | derive the layout after every stage |
| [`widest`](#widest) | largest feature and target sizes a pipeline buffer must hold between stages |
| [`run`](#run) | apply stages in order, alternating between two buffers sized by widest and ending in output |

---

## Types

### Transform

```mach
pub rec Transform {
    context: ptr;
    layout:  fun(ptr, *Layout, *Layout) u1;
    apply:   fun(ptr, *Layout, Example, Example, *std.rand.Rng) u1;
}
```

one stage of a pipeline. apply must be safe to call from several threads at once

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | parameters borrowed by both callbacks, kept at a stable address by their owner |
| `layout` | `fun(ptr, *Layout, *Layout) u1` | derive the output layout from an input layout, returning zero when the input is unsupported |
| `apply` | `fun(ptr, *Layout, Example, Example, *std.rand.Rng) u1` | write the transformed input example to a distinct output, drawing only from the stream, returning zero for invalid values |

### Normalize

```mach
pub rec Normalize {
    transform: Transform;
    mean:      *f64;
    deviation: *f64;
    channels:  usize;
}
```

subtract a mean and divide by a deviation, per channel along the first feature axis or for every value

| Field | Type | |
| :--- | :--- | :--- |
| `transform` | `Transform` | stage view over these parameters |
| `mean` | `*f64` | borrowed per-channel means |
| `deviation` | `*f64` | borrowed positive per-channel deviations |
| `channels` | `usize` | one for every value, otherwise the first feature axis length |

### Crop

```mach
pub rec Crop {
    transform: Transform;
    height:    usize;
    width:     usize;
    padding:   usize;
}
```

cut a random window from images zero-padded on every side of the last two axes

| Field | Type | |
| :--- | :--- | :--- |
| `transform` | `Transform` | stage view over these parameters |
| `height` | `usize` | positive output rows |
| `width` | `usize` | positive output columns |
| `padding` | `usize` | zero rows and columns added on each side before cutting |

### Flip

```mach
pub rec Flip {
    transform:   Transform;
    probability: f64;
}
```

mirror the last feature axis with a fixed probability

| Field | Type | |
| :--- | :--- | :--- |
| `transform` | `Transform` | stage view over these parameters |
| `probability` | `f64` | chance in [0, 1] of mirroring each example |

### OneHot

```mach
pub rec OneHot {
    transform: Transform;
    classes:   usize;
}
```

expand a scalar class index target into a vector with a single one

| Field | Type | |
| :--- | :--- | :--- |
| `transform` | `Transform` | stage view over these parameters |
| `classes` | `usize` | positive number of classes |

## Functions

### normalize

```mach
pub fun normalize(n: *Normalize, mean: *f64, deviation: *f64, channels: usize) Transform
```

create a normalization stage. keep the record and arrays alive while it is used

| Parameter | |
| :--- | :--- |
| `n` | destination at a stable address |
| `mean` | channels readable means |
| `deviation` | channels readable positive deviations |
| `channels` | positive channel count |
| **returns** | stage view |

### crop

```mach
pub fun crop(c: *Crop, height: usize, width: usize, padding: usize) Transform
```

create a random padded crop stage. keep the record alive while it is used

| Parameter | |
| :--- | :--- |
| `c` | destination at a stable address |
| `height` | positive output rows |
| `width` | positive output columns |
| `padding` | zero border on each side |
| **returns** | stage view |

### flip

```mach
pub fun flip(f: *Flip, probability: f64) Transform
```

create a horizontal flip stage. keep the record alive while it is used

| Parameter | |
| :--- | :--- |
| `f` | destination at a stable address |
| `probability` | chance in [0, 1] of mirroring |
| **returns** | stage view |

### one_hot

```mach
pub fun one_hot(o: *OneHot, classes: usize) Transform
```

create a one-hot target stage. keep the record alive while it is used

| Parameter | |
| :--- | :--- |
| `o` | destination at a stable address |
| `classes` | positive number of classes |
| **returns** | stage view |

### stream

```mach
pub fun stream(seed: u64, epoch: u64, position: u64) std.rand.Rng
```

independent random stream of one example, the same for every run, thread and worker count

| Parameter | |
| :--- | :--- |
| `seed` | run seed |
| `epoch` | epoch number |
| `position` | example position within the epoch |
| **returns** | generator whose words all depend on every argument |

### plan

```mach
pub fun plan(stages: *Transform, n: usize, input: Layout, layouts: *Layout) u1
```

derive the layout after every stage

| Parameter | |
| :--- | :--- |
| `stages` | n stages applied in order |
| `n` | number of stages |
| `input` | layout of the source examples |
| `layouts` | n + 1 writable layouts receiving the input then each stage's output |
| **returns** | one when every stage accepts its input and every shape is valid |

### widest

```mach
pub fun widest(layouts: *Layout, n: usize) Layout
```

largest feature and target sizes a pipeline buffer must hold between stages

| Parameter | |
| :--- | :--- |
| `layouts` | n + 1 planned layouts |
| `n` | positive number of stages |
| **returns** | layout whose shapes are flat vectors of the widest sizes over every stage input |

### run

```mach
pub fun run(stages: *Transform, layouts: *Layout, n: usize, source: Example, spare: Example, output: Example, rng: *std.rand.Rng) u1
```

apply stages in order, alternating between two buffers sized by widest and ending in output

| Parameter | |
| :--- | :--- |
| `stages` | n stages |
| `layouts` | n + 1 planned layouts |
| `n` | positive number of stages |
| `source` | example in the first layout, overwritten |
| `spare` | second buffer of the same size |
| `output` | buffers sized for the last layout, distinct from both |
| `rng` | the example's stream, advanced by every stage that draws |
| **returns** | one when every stage succeeds |

