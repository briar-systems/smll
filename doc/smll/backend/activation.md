[smll](../README.md) / [backend](README.md) / **activation**

# smll.backend.activation

scalar factors shared by the host and shader implementations of transformer activations

Source: [`src/backend/activation.mach`](../../../src/backend/activation.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Real`](#real) | `def` | match the arithmetic of the kernel so constants never require a wider device type |

| Functions | |
| :--- | :--- |
| [`gate`](#gate) | argument to the logistic form of the tanh GELU gate |
| [`gaussian`](#gaussian) | odd error function for the Gaussian activation, with the exponential supplied by the device |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `GELU_SCALE` | `Real` | `0.7978845608028654` | sqrt(2 / pi) in the tanh approximation to GELU |
| `GELU_CUBIC` | `Real` | `0.044715` | cubic coefficient in the tanh approximation to GELU |
| `ROOT_HALF` | `Real` | `0.7071067811865476` | normal distribution argument scale |

## Types

### Real

Declared by the first of these arms whose condition holds.

Where `$mach.build.arch == $mach.arch.spirv`:

```mach
pub def Real: f32
```

Otherwise:

```mach
pub def Real: f64
```

match the arithmetic of the kernel so constants never require a wider device type

## Functions

### gate

```mach
pub fun gate(x: Real) Real
```

argument to the logistic form of the tanh GELU gate

| Parameter | |
| :--- | :--- |
| `x` | activation input |
| **returns** | twice the argument of tanh |

### gaussian

```mach
pub fun gaussian(x: Real, decay: Real) Real
```

odd error function for the Gaussian activation, with the exponential supplied by the device

| Parameter | |
| :--- | :--- |
| `x` | argument |
| `decay` | exp(-x*x) |
| **returns** | approximate error function |

