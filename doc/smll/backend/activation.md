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
| [`approx_complementary`](#approx_complementary) | 5-term Abramowitz and Stegun 7.1.26 approximation to erfc(\|x\|), matching shaders and narrow CPU kernels |
| [`complementary`](#complementary) | complementary error function of a non-negative argument, with exp(-ax*ax) supplied by the caller |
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
| `REACH` | `Real` | `0.3275911` | Abramowitz and Stegun 7.1.26, evaluated in binary32 on shaders and narrow CPU kernels |
| `FIRST` | `Real` | `0.254829592` |  |
| `SECOND` | `Real` | `-0.284496736` |  |
| `THIRD` | `Real` | `1.421413741` |  |
| `FOURTH` | `Real` | `-1.453152027` |  |
| `FIFTH` | `Real` | `1.061405429` |  |
| `CODY_SMALL` | `f64` | `0.46875` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_MID` | `f64` | `4.0` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `INV_SQRT_PI` | `f64` | `0.5641895835477563` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_A0` | `f64` | `3.1611237438705655` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_A1` | `f64` | `113.86415415105016` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_A2` | `f64` | `377.485237685302` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_A3` | `f64` | `3209.3775891384694` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_A4` | `f64` | `0.18577770618460315` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_B0` | `f64` | `23.601290952344122` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_B1` | `f64` | `244.02463793444417` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_B2` | `f64` | `1282.6165260773723` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_B3` | `f64` | `2844.236833439171` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_C0` | `f64` | `0.5641884969886701` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_C1` | `f64` | `8.883149794388377` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_C2` | `f64` | `66.11919063714163` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_C3` | `f64` | `298.6351381974001` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_C4` | `f64` | `881.952221241769` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_C5` | `f64` | `1712.0476126340707` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_C6` | `f64` | `2051.0783778260716` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_C7` | `f64` | `1230.3393547979972` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_C8` | `f64` | `2.1531153547440383e-08` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_D0` | `f64` | `15.744926110709835` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_D1` | `f64` | `117.6939508913125` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_D2` | `f64` | `537.1811018620099` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_D3` | `f64` | `1621.3895745666903` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_D4` | `f64` | `3290.7992357334597` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_D5` | `f64` | `4362.619090143247` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_D6` | `f64` | `3439.3676741437216` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_D7` | `f64` | `1230.3393548037495` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_P0` | `f64` | `0.30532663496123236` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_P1` | `f64` | `0.36034489994980445` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_P2` | `f64` | `0.12578172611122926` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_P3` | `f64` | `0.016083785148742275` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_P4` | `f64` | `0.0006587491615298378` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_P5` | `f64` | `0.016315387137302097` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_Q0` | `f64` | `2.568520192289822` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_Q1` | `f64` | `1.8729528499234604` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_Q2` | `f64` | `0.5279051029514285` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_Q3` | `f64` | `0.06051834131244132` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |
| `CODY_Q4` | `f64` | `0.0023352049762686918` where `$mach.build.arch != $mach.arch.spirv` | Cody (1969) rational Chebyshev coefficients for binary64 erf and erfc across three magnitude regions |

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

### approx_complementary

```mach
pub fun approx_complementary(ax: Real, decay: Real) Real
```

5-term Abramowitz and Stegun 7.1.26 approximation to erfc(|x|), matching shaders and narrow CPU kernels

| Parameter | |
| :--- | :--- |
| `ax` | non-negative magnitude |
| `decay` | exp(-ax*ax) |
| **returns** | approximate erfc(ax) |

### complementary

```mach
pub fun complementary(ax: Real, decay: Real) Real
```

complementary error function of a non-negative argument, with exp(-ax*ax) supplied by the caller

| Parameter | |
| :--- | :--- |
| `ax` | non-negative magnitude |
| `decay` | exp(-ax*ax) |
| **returns** | erfc(ax) |

### gaussian

```mach
pub fun gaussian(x: Real, decay: Real) Real
```

odd error function for the Gaussian activation, with the exponential supplied by the device

| Parameter | |
| :--- | :--- |
| `x` | argument |
| `decay` | exp(-x*x) |
| **returns** | error function |

