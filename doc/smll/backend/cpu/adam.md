[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **adam**

# smll.backend.cpu.adam

fused Adam/AdamW updates and overflow checks over strided rank-four spaces

updates run in binary32 for single storage and binary64 for double storage, widening 16-bit gradients a stage at a time

Source: [`src/backend/cpu/adam.mach`](../../../../src/backend/cpu/adam.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`covers`](#covers) | whether a command is evaluated here |
| [`evaluate`](#evaluate) | evaluate every element of a validated adam command |

---

## Functions

### covers

```mach
pub fun covers(c: *smll.backend.Command) u1
```

whether a command is evaluated here

| Parameter | |
| :--- | :--- |
| `c` | validated adam command |
| **returns** | one for single or double precision |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command, p: *smll.backend.Adam)
```

evaluate every element of a validated adam command

| Parameter | |
| :--- | :--- |
| `c` | command covers accepts |
| `p` | Adam parameters from c.kind.adam |

