[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **sdpa**

# smll.backend.cpu.sdpa

reference of scaled dot-product attention (sdpa) on the CPU, in binary64 over any strides and precisions

a device's fused attention is compared with it. the CPU itself composes attention from products and rows of softmax,
which its kernels run faster than one query at a time

Source: [`src/backend/cpu/sdpa.mach`](../../../../src/backend/cpu/sdpa.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`scalar`](#scalar) | evaluate an attention command |
| [`grad_scalar`](#grad_scalar) | evaluate a fused attention backward command in binary64 |

---

## Functions

### scalar

```mach
pub fun scalar(c: *smll.backend.Command, s: *smll.backend.Sdpa)
```

evaluate an attention command

| Parameter | |
| :--- | :--- |
| `c` | validated sdpa command over host-mapped storage |
| `s` | its payload |

### grad_scalar

```mach
pub fun grad_scalar(c: *smll.backend.Command, g: *smll.backend.SdpaGrad)
```

evaluate a fused attention backward command in binary64

| Parameter | |
| :--- | :--- |
| `c` | validated sdpa_grad command over host-mapped storage |
| `g` | its payload |

