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
| [`silu_slope`](#silu_slope) | derivative of x times its logistic gate |
| [`gelu_slope`](#gelu_slope) | derivative of the tanh GELU approximation |
| [`normal_slope`](#normal_slope) | derivative of GELU using the same exponential in the distribution and its density |
| [`gaussian`](#gaussian) | odd error function for the Gaussian activation, with the exponential supplied by the device |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `GELU_SCALE` | `Real` | `0.7978845608028654` | sqrt(2 / pi) in the tanh approximation to GELU |
| `GELU_CUBIC` | `Real` | `0.044715` | cubic coefficient in the tanh approximation to GELU |
| `ROOT_HALF` | `Real` | `0.7071067811865476` | normal distribution argument scale |
| `ERF_SLOPE` | `Real` | `1.1283791670955126` | derivative of erf at zero |
| `NORMAL_PEAK` | `Real` | `0.3989422804014327` | standard normal density at zero |
| `REACH` | `Real` | `0.3275911` | Abramowitz and Stegun 7.1.26, evaluated in the arithmetic precision of the device |
| `FIRST` | `Real` | `0.254829592` |  |
| `SECOND` | `Real` | `-0.284496736` |  |
| `THIRD` | `Real` | `1.421413741` |  |
| `FOURTH` | `Real` | `-1.453152027` |  |
| `FIFTH` | `Real` | `1.061405429` |  |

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

### silu_slope

```mach
pub fun silu_slope(x: Real, g: Real) Real
```

derivative of x times its logistic gate

| Parameter | |
| :--- | :--- |
| `x` | activation input |
| `g` | sigmoid of x |
| **returns** | SiLU slope |

### gelu_slope

```mach
pub fun gelu_slope(x: Real, g: Real) Real
```

derivative of the tanh GELU approximation

| Parameter | |
| :--- | :--- |
| `x` | activation input |
| `g` | sigmoid of gate(x) |
| **returns** | GELU slope |

### normal_slope

```mach
pub fun normal_slope(x: Real, decay: Real) Real
```

derivative of GELU using the same exponential in the distribution and its density

| Parameter | |
| :--- | :--- |
| `x` | activation input |
| `decay` | exp(-x*x/2) |
| **returns** | Gaussian GELU slope |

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

