[smll](../README.md) / [models](README.md) / **rope**

# smll.models.rope

rotary position frequencies and the ways published models stretch them to longer contexts

Source: [`src/models/rope.mach`](../../../src/models/rope.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Llama3`](#llama3) | `rec` | the frequencies Llama 3.1 and later were trained with |
| [`Yarn`](#yarn) | `rec` | frequencies stretched by YaRN |
| [`Scaling`](#scaling) | `tag` | how the frequencies differ from the plain powers of theta |

| Functions | |
| :--- | :--- |
| [`valid`](#valid) | whether a stretch has settings in range |
| [`gain`](#gain) | scale of the cosines and sines that rotate queries and keys |
| [`rates`](#rates) | angle that each pair of features turns by from one position to the next |
| [`read`](#read) | read theta and the stretch from a Hugging Face config.json, which holds them in rope_theta and rope_scaling or together in rope_parameters |

---

## Types

### Llama3

```mach
pub rec Llama3 {
    factor:   f64;
    low:      f64;
    high:     f64;
    original: usize;
}
```

the frequencies Llama 3.1 and later were trained with

| Field | Type | |
| :--- | :--- | :--- |
| `factor` | `f64` | divides every frequency that turns fewer than low times over the original context |
| `low` | `f64` | turns below which a frequency is divided whole |
| `high` | `f64` | turns above which a frequency is kept, those between are blended |
| `original` | `usize` | positions of the context before stretching |

### Yarn

```mach
pub rec Yarn {
    factor:   f64;
    fast:     f64;
    slow:     f64;
    original: usize;
    gain:     f64;
}
```

frequencies stretched by YaRN

| Field | Type | |
| :--- | :--- | :--- |
| `factor` | `f64` | divides the slow frequencies |
| `fast` | `f64` | turns over the original context above which a frequency is kept |
| `slow` | `f64` | turns below which it is divided whole, those between are blended by their index |
| `original` | `usize` | positions of the context before stretching |
| `gain` | `f64` | scale of every rotated query and key |

### Scaling

```mach
pub tag Scaling: u8 {
    none;
    linear: f64;
    llama3: Llama3;
    yarn:   Yarn;
}
```

how the frequencies differ from the plain powers of theta

| Case | Payload | |
| :--- | :--- | :--- |
| `none` |  | they do not |
| `linear` | `f64` | all are divided by one factor |
| `llama3` | `Llama3` | slow ones are divided, judged by their own turns |
| `yarn` | `Yarn` | slow ones are divided, judged by their index, and the rotated features are scaled |

## Functions

### valid

```mach
pub fun valid(s: Scaling) u1
```

whether a stretch has settings in range

| Parameter | |
| :--- | :--- |
| `s` | stretch |
| **returns** | one when factors are finite and at least one, bounds are ordered and positive, and the original context is not empty |

### gain

```mach
pub fun gain(s: Scaling) f64
```

scale of the cosines and sines that rotate queries and keys

| Parameter | |
| :--- | :--- |
| `s` | stretch |
| **returns** | its gain, one for every kind but YaRN |

### rates

```mach
pub fun rates(out: *f64, pairs: usize, theta: f64, s: Scaling)
```

angle that each pair of features turns by from one position to the next

| Parameter | |
| :--- | :--- |
| `out` | receives pairs values, from the fastest to the slowest |
| `pairs` | half the depth of a head |
| `theta` | base of the frequencies, above one |
| `s` | stretch valid accepts |

### read

```mach
pub fun read(root: *json.lib.json.Value, theta: *f64, out: *Scaling) u1
```

read theta and the stretch from a Hugging Face config.json, which holds them in rope_theta and rope_scaling or
together in rope_parameters

| Parameter | |
| :--- | :--- |
| `root` | configuration object |
| `theta` | receives the base of the frequencies |
| `out` | receives the stretch, one valid accepts |
| **returns** | one on success, zero for a missing theta, a kind this module lacks or settings out of range |

