[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **sdpa**

# smll.backend.cpu.sdpa

scaled dot-product attention (sdpa) on the CPU in vector lanes over any strides

each query coordinate (b, h, r) belongs to one thread and runs in binary32, or in binary64 for a binary64 output,
without fused multiply-add contraction so every lane and tail rounds alike. keys up to SCORE_SPAN stay in stack
workspace so scores and weights are computed once per key; longer histories stream across chunks. the scalar
reference evaluates arbitrary depths and mixed precisions wider than the working type

Source: [`src/backend/cpu/sdpa.mach`](../../../../src/backend/cpu/sdpa.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`scalar`](#scalar) | exact scalar binary64 evaluation of all query rows for backend conformance reference |
| [`evaluate`](#evaluate) | evaluate flattened query rows [first_row, last_row) of an sdpa command |

---

## Functions

### scalar

```mach
pub fun scalar(c: *smll.backend.Command, s: *smll.backend.Sdpa)
```

exact scalar binary64 evaluation of all query rows for backend conformance reference

| Parameter | |
| :--- | :--- |
| `c` | validated sdpa command |
| `s` | sdpa payload parameters |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command, s: *smll.backend.Sdpa, first_row: usize, last_row: usize)
```

evaluate flattened query rows [first_row, last_row) of an sdpa command

| Parameter | |
| :--- | :--- |
| `c` | validated sdpa command |
| `s` | sdpa payload parameters |
| `first_row` | first flattened (batch, head, row) index |
| `last_row` | exclusive upper flattened (batch, head, row) index |

