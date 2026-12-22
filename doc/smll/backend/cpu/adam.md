[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **adam**

# smll.backend.cpu.adam

fused Adam/AdamW updates and overflow checks over strided rank-four spaces

updates run in binary32 for single storage and binary64 for double storage, with 16-bit gradients widened a stage at a
time. in check mode (more[2] carries an int32 flag) no tensor is modified and any non-finite m, v or w or rounding
overflow raises the flag to one without ever clearing it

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
| `c` | validated command |
| **returns** | one for adam commands in single or double precision |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command)
```

evaluate every element of a validated adam command

| Parameter | |
| :--- | :--- |
| `c` | command covers accepts |

