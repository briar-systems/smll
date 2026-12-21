[smll](../README.md) / [backend](README.md) / **activation**

# smll.backend.activation

scalar factors shared by the host and shader implementations of transformer activations

Source: [`src/backend/activation.mach`](../../../src/backend/activation.mach)

| Functions | |
| :--- | :--- |
| [`gate`](#gate) | argument to the logistic form of the tanh GELU gate |
| [`gaussian`](#gaussian) | odd error function for the Gaussian activation, with the exponential supplied by the device |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `GELU_SCALE` | `f64` | `0.7978845608028654` | sqrt(2 / pi) in the tanh approximation to GELU |
| `GELU_CUBIC` | `f64` | `0.044715` | cubic coefficient in the tanh approximation to GELU |
| `ROOT_HALF` | `f64` | `0.7071067811865476` | normal distribution argument scale |

## Functions

### gate

```mach
pub fun gate[T](x: T) T
```

argument to the logistic form of the tanh GELU gate

| Parameter | |
| :--- | :--- |
| `[T]` | f32 or f64 |
| `x` | activation input |
| **returns** | twice the argument of tanh |

### gaussian

```mach
pub fun gaussian[T](x: T, decay: T) T
```

odd error function for the Gaussian activation, with the exponential supplied by the device

| Parameter | |
| :--- | :--- |
| `[T]` | f32 or f64 |
| `x` | argument |
| `decay` | exp(-x*x) |
| **returns** | approximate error function |

