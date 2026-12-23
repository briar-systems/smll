[smll](../README.md) / [nn](README.md) / **sample**

# smll.nn.sample

choosing the next token from host-side scores. one settings record covers greedy, tempered, top-k and nucleus sampling

Source: [`src/nn/sample.mach`](../../../src/nn/sample.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Settings`](#settings) | `rec` | how one index is chosen |

| Functions | |
| :--- | :--- |
| [`greedy`](#greedy) | settings that always pick the highest score |
| [`tempered`](#tempered) | settings that sample the whole distribution at a temperature, for the caller to narrow with top_k or top_p |
| [`argmax`](#argmax) | index of the highest score in O(count), the lowest such index when several are equal |
| [`pick`](#pick) | choose one index under the settings, without allocating and without changing the scores |

---

## Types

### Settings

```mach
pub rec Settings {
    temperature: f64;
    top_k:       usize;
    top_p:       f64;
}
```

how one index is chosen. the fields apply in order: temperature, then top_k, then top_p over what top_k kept

every field reaches greedy choice at its own limit, so the zero record is greedy

| Field | Type | |
| :--- | :--- | :--- |
| `temperature` | `f64` | finite divisor of the scores before they become probabilities. zero or less picks the highest score |
| `top_k` | `usize` | number of highest scores kept, zero for all. equal scores at the edge keep the lower indices |
| `top_p` | `f64` | probability mass of the nucleus, the fewest most likely indices that reach it. one or more keeps all |

## Functions

### greedy

```mach
pub fun greedy() Settings
```

settings that always pick the highest score

| Parameter | |
| :--- | :--- |
| **returns** | the zero record |

### tempered

```mach
pub fun tempered(temperature: f64) Settings
```

settings that sample the whole distribution at a temperature, for the caller to narrow with top_k or top_p

| Parameter | |
| :--- | :--- |
| `temperature` | positive finite divisor of the scores, one for the distribution as scored |
| **returns** | settings that keep every index |

### argmax

```mach
pub fun argmax(scores: *f64, count: usize) usize
```

index of the highest score in O(count), the lowest such index when several are equal

| Parameter | |
| :--- | :--- |
| `scores` | pointer to count readable scores, NaNs rank last |
| `count` | positive number of scores |
| **returns** | index below count |

### pick

```mach
pub fun pick(how: Settings, scores: *f64, count: usize, rng: *std.rand.Rng, scratch: *usize) usize
```

choose one index under the settings, without allocating and without changing the scores

finding the highest score takes O(count). keeping the top_k best, when that is fewer than count, takes at most
O(count log top_k) and one comparison for each score that does not make the cut. a nucleus of n indices out of
the k kept takes O(k + n log k), and the draw O(k). greedy settings stop after the first step and draw nothing,
every valid random draw advances rng by one value

| Parameter | |
| :--- | :--- |
| `how` | settings |
| `scores` | pointer to count readable scores, higher for more likely, NaNs ignored and positive infinities share all mass |
| `count` | positive number of scores |
| `rng` | stream the draw comes from |
| `scratch` | pointer to count writable indices, overwritten. unused by greedy settings |
| **returns** | chosen index below count, zero when all scores are NaN or negative infinity |

