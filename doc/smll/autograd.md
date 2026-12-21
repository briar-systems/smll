[smll](README.md) / **autograd**

# smll.autograd

reverse-mode differentiation over a recorded tape, with Hessian-vector products by differentiating backward again

Source: [`src/autograd.mach`](../../src/autograd.mach)

| Functions | |
| :--- | :--- |
| [`backward`](#backward) | seed a scalar with one and accumulate gradients into reachable parameters |
| [`hessian_vector`](#hessian_vector) | differentiate a scalar gradient along one direction without materializing the Hessian |

---

## Functions

### backward

```mach
pub fun backward(t: *Tape, loss: *Tensor) u1
```

seed a scalar with one and accumulate gradients into reachable parameters

| Parameter | |
| :--- | :--- |
| `t` | unused training tape |
| `loss` | tracked single-element result |
| **returns** | one on success, zero with the error in failure |

### hessian_vector

```mach
pub fun hessian_vector(t: *Tape, loss: *Tensor, x: *Tensor, direction: *Tensor) *Tensor
```

differentiate a scalar gradient along one direction without materializing the Hessian

| Parameter | |
| :--- | :--- |
| `t` | unconsumed training tape, consumed on success |
| `loss` | tracked scalar output |
| `x` | dense tracked leaf or bound parameter on the tape |
| `direction` | same shape as x, interpreted as constant |
| **returns** | Hessian times direction, or nil on failure. persistent model gradients are unchanged |

