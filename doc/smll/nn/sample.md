[smll](../README.md) / [nn](README.md) / **sample**

# smll.nn.sample

choosing the next token from host-side scores. one settings record covers greedy, tempered, top-k, nucleus and min-p
sampling, and penalize lowers the scores of what was already chosen

Source: [`src/nn/sample.mach`](../../../src/nn/sample.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Settings`](#settings) | `rec` | how one index is chosen |
| [`Penalties`](#penalties) | `rec` | how much less likely an index becomes once it was chosen |

| Functions | |
| :--- | :--- |
| [`greedy`](#greedy) | settings that always pick the highest score |
| [`tempered`](#tempered) | settings that sample the whole distribution at a temperature, for the caller to narrow with top_k, top_p or min_p |
| [`argmax`](#argmax) | index of the highest score in O(count), the lowest such index when several are equal |
| [`penalize`](#penalize) | lower the scores of indices that were already chosen, before pick |
| [`pick`](#pick) | choose one index under the settings, without allocating and without changing the scores |

---

## Types

### Settings

```mach
pub rec Settings {
    temperature: f64;
    top_k:       usize;
    top_p:       f64;
    min_p:       f64;
}
```

how one index is chosen. the fields apply in order: temperature, then top_k, then top_p over what top_k kept, then
min_p over what is left

every field reaches greedy choice at its own limit, so the zero record is greedy

| Field | Type | |
| :--- | :--- | :--- |
| `temperature` | `f64` | finite divisor of the scores before they become probabilities. zero or less picks the highest score |
| `top_k` | `usize` | number of highest scores kept, zero for all. equal scores at the edge keep the lower indices |
| `top_p` | `f64` | probability mass of the nucleus, the fewest most likely indices that reach it. one or more keeps all |
| `min_p` | `f64` | least probability an index may have, as a share of the highest one. zero keeps all, one only the highest |

### Penalties

```mach
pub rec Penalties {
    repetition: f64;
    frequency:  f64;
    presence:   f64;
}
```

how much less likely an index becomes once it was chosen. the zero record changes nothing

| Field | Type | |
| :--- | :--- | :--- |
| `repetition` | `f64` | divides the positive scores and multiplies the negative ones of every index seen, zero or one for none |
| `frequency` | `f64` | taken off the score of an index for each time it was seen |
| `presence` | `f64` | taken off the score of every index seen, however often |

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

settings that sample the whole distribution at a temperature, for the caller to narrow with top_k, top_p or min_p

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

### penalize

```mach
pub fun penalize(how: Penalties, scores: *f64, count: usize, ids: *usize, seen: usize, scratch: *usize) u1
```

lower the scores of indices that were already chosen, before pick. the repetition penalty comes first, then the
other two. takes O(seen) and allocates nothing

scores of NaN or infinity stay as they are

| Parameter | |
| :--- | :--- |
| `how` | penalties, finite and with no negative repetition. negative frequency and presence favour what was seen |
| `scores` | pointer to count writable scores, higher for more likely |
| `count` | positive number of scores |
| `ids` | pointer to seen readable indices, one for each time an index was chosen |
| `seen` | number of ids, zero to change nothing |
| `scratch` | pointer to count writable indices, partly overwritten |
| **returns** | one on success, zero with the scores unchanged for a penalty out of range or an id at or past count |

### pick

```mach
pub fun pick(how: Settings, scores: *f64, count: usize, rng: *std.rand.Rng, scratch: *usize) usize
```

choose one index under the settings, without allocating and without changing the scores

finding the highest score takes O(count). keeping the top_k best, when that is fewer than count, takes at most
O(count log top_k) and one comparison for each score that does not make the cut. without top_k only the c indices that
top_p and min_p could keep are ranked, which are few unless the scores are nearly equal, and a nucleus of n of them
takes O(count + n log c). greedy settings stop after the first step and draw nothing, every valid random draw advances
rng by one value

| Parameter | |
| :--- | :--- |
| `how` | settings |
| `scores` | pointer to count readable scores, higher for more likely, NaNs ignored and positive infinities share all mass |
| `count` | positive number of scores |
| `rng` | stream the draw comes from |
| `scratch` | pointer to count writable indices, overwritten. unused by greedy settings |
| **returns** | chosen index below count, zero when all scores are NaN or negative infinity |

