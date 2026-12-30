[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **select**

# smll.backend.cpu.select

vectorized and reference argmax and topk row selection on the CPU

Source: [`src/backend/cpu/select.mach`](../../../../src/backend/cpu/select.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`before`](#before) | strict total ordering for row selection: non-NaN before NaN, higher value before lower, lower index on ties |
| [`scalar_argmax`](#scalar_argmax) | reference scalar argmax over every output coordinate, ignoring alpha, beta, b and bias |
| [`scalar_topk`](#scalar_topk) | reference zero-allocation topk using an in-place worst-at-root binary heap directly in more[0] |
| [`evaluate_argmax`](#evaluate_argmax) | vectorized argmax on contiguous rows, delegating strided rows to scalar_argmax |
| [`evaluate_topk`](#evaluate_topk) | vectorized topk on contiguous rows with k \<= STACK_K, delegating strided or wide-k rows to scalar_topk |

---

## Functions

### before

```mach
pub fun before(va: f64, ia: usize, vb: f64, ib: usize) u1
```

strict total ordering for row selection: non-NaN before NaN, higher value before lower, lower index on ties

| Parameter | |
| :--- | :--- |
| `va` | first value |
| `ia` | first index |
| `vb` | second value |
| `ib` | second index |
| **returns** | one when (va, ia) strictly precedes (vb, ib) |

### scalar_argmax

```mach
pub fun scalar_argmax(c: *smll.backend.Command)
```

reference scalar argmax over every output coordinate, ignoring alpha, beta, b and bias

| Parameter | |
| :--- | :--- |
| `c` | validated argmax command |

### scalar_topk

```mach
pub fun scalar_topk(c: *smll.backend.Command)
```

reference zero-allocation topk using an in-place worst-at-root binary heap directly in more[0]

| Parameter | |
| :--- | :--- |
| `c` | validated topk command |

### evaluate_argmax

```mach
pub fun evaluate_argmax(c: *smll.backend.Command)
```

vectorized argmax on contiguous rows, delegating strided rows to scalar_argmax

| Parameter | |
| :--- | :--- |
| `c` | validated argmax command |

### evaluate_topk

```mach
pub fun evaluate_topk(c: *smll.backend.Command)
```

vectorized topk on contiguous rows with k \<= STACK_K, delegating strided or wide-k rows to scalar_topk

| Parameter | |
| :--- | :--- |
| `c` | validated topk command |

