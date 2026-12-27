[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **dropout**

# smll.backend.cpu.dropout

host Philox4x32-10 dropout evaluation over logical row-major coordinates

Source: [`src/backend/cpu/dropout.mach`](../../../../src/backend/cpu/dropout.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`evaluate_scalar`](#evaluate_scalar) | exact scalar reference evaluating every coordinate in logical order |
| [`evaluate`](#evaluate) | evaluate linear logical elements [first, last), caching each four-word Philox block |

---

## Functions

### evaluate_scalar

```mach
pub fun evaluate_scalar(c: *smll.backend.Command, d: *smll.backend.Dropout)
```

exact scalar reference evaluating every coordinate in logical order

| Parameter | |
| :--- | :--- |
| `c` | validated dropout command |
| `d` | dropout key, offset and threshold |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command, d: *smll.backend.Dropout, first: usize, last: usize)
```

evaluate linear logical elements [first, last), caching each four-word Philox block

| Parameter | |
| :--- | :--- |
| `c` | validated dropout command |
| `d` | dropout key, offset and threshold |
| `first` | inclusive start element index |
| `last` | exclusive end element index |

