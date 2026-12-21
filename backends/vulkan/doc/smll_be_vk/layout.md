[smll_be_vk](README.md) / **layout**

# smll_be_vk.layout

shared host and SPIR-V command encoding

Source: [`src/layout.mach`](../../src/layout.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Blocking`](#blocking) | `rec` | product blocking, specialized per pipeline as constants numbered in field order |
| [`Shape`](#shape) | `rec` | push constants in physical elements, mirroring the backend command |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `TILE` | `u32` | `8` | product tile width and height |
| `GROUP` | `u32` | `TILE * TILE` | invocations per workgroup of the general kernel |
| `BLOCK_M` | `u32` | `128` | largest product output rows per workgroup |
| `BLOCK_N` | `u32` | `128` | largest product output columns per workgroup |
| `BLOCK_K` | `u32` | `8` | largest inner elements staged per step |
| `THREAD_M` | `u32` | `8` | largest product output rows per invocation |
| `THREAD_N` | `u32` | `8` | largest product output columns per invocation |
| `THREADS` | `u32` | `256` | invocations per product workgroup in every blocking |
| `LARGE` | `Blocking` | `Blocking{...}` |  |
| `SMALL` | `Blocking` | `Blocking{...}` |  |
| `FILL` | `u32` | `0` | alpha everywhere |
| `COPY` | `u32` | `1` | identity |
| `ADD` | `u32` | `2` | addition |
| `SUB` | `u32` | `3` | subtraction |
| `MUL` | `u32` | `4` | multiplication |
| `DIV` | `u32` | `5` | division |
| `RELU` | `u32` | `6` | rectification |
| `STEP` | `u32` | `7` | one where positive |
| `SIGMOID` | `u32` | `8` | logistic activation |
| `TANH` | `u32` | `9` | hyperbolic tangent |
| `EXP` | `u32` | `10` | natural exponential |
| `LOG` | `u32` | `11` | natural logarithm |
| `SQRT` | `u32` | `12` | square root |
| `PRODUCT` | `u32` | `13` | contraction over the inner axis |
| `SUM` | `u32` | `14` | sum over the inner axis |
| `MAXIMUM` | `u32` | `15` | maximum over the inner axis, propagating NaN |
| `GATHER` | `u32` | `16` | indexed rows |
| `SCATTER` | `u32` | `17` | segmented row sums |
| `WEIGHT` | `u32` | `18` | product with a zero mask suppressing the first input |
| `SILU` | `u32` | `19` | sigmoid linear unit |
| `GELU` | `u32` | `20` | tanh GELU |
| `ERF` | `u32` | `21` | error function |
| `GELU_ERF` | `u32` | `22` | Gaussian GELU |
| `SILU_GRAD` | `u32` | `23` | silu backward |
| `GELU_GRAD` | `u32` | `24` | gelu backward |
| `ERF_GRAD` | `u32` | `25` | erf backward |
| `GELU_ERF_GRAD` | `u32` | `26` | gelu_erf backward |
| `RMS` | `u32` | `27` | root mean square normalization with gain |
| `LAYER` | `u32` | `28` | centered layer normalization with gain |
| `ENTROPY` | `u32` | `29` | sparse negative log likelihood from logits |
| `ENTROPY_GRAD` | `u32` | `30` | softmax minus the target indicator |
| `ADAPTIVE` | `u32` | `31` | normalized optimizer direction |
| `ROW` | `u32` | `3` | one workgroup per dense row |
| `ELEMENT` | `u32` | `0` | one invocation per output element |
| `TILED` | `u32` | `1` | one product workgroup per output block, through the product entry point |
| `GROUPED` | `u32` | `2` | one workgroup per output and inner chunk |
| `SINGLE` | `u32` | `0` | binary32 storage |
| `INT32` | `u32` | `1` | two's complement 32-bit storage |
| `HALF` | `u32` | `2` | binary16 storage, two elements per word with the first in the low half |
| `BFLOAT` | `u32` | `3` | upper half of a binary32, packed like half |
| `A` | `u32` | `0` | first input binding |
| `B` | `u32` | `1` | second input binding |
| `Y` | `u32` | `2` | output binding |
| `TYPE_WIDTH` | `u32` | `4` | bits per binding in types, at binding times width |
| `TYPE_MASK` | `u32` | `0x7` | storage code within a binding's bits |
| `ALIASED` | `u32` | `0x8` | an input shares the output buffer, so its 16-bit words are read atomically |
| `REAL` | `u32` | `0` | binary32 arithmetic, converting on load and store |
| `INTEGER` | `u32` | `1` | exact two's complement arithmetic over int32 operands |

## Types

### Blocking

```mach
pub rec Blocking {
    m:    u32;
    n:    u32;
    k:    u32;
    rows: u32;
    cols: u32;
}
```

product blocking, specialized per pipeline as constants numbered in field order.
rows divide m and cols divide n, with m / rows * n / cols equal to THREADS, and each field at most its maximum

| Field | Type | |
| :--- | :--- | :--- |
| `m` | `u32` | output rows per workgroup |
| `n` | `u32` | output columns per workgroup |
| `k` | `u32` | inner elements staged per step |
| `rows` | `u32` | output rows per invocation |
| `cols` | `u32` | output columns per invocation |

### Shape

```mach
pub rec Shape {
    op:     u32;
    mode:   u32;
    types:  u32;
    number: u32;
    inner:  u32;
    d0:     u32;
    d1:     u32;
    d2:     u32;
    d3:     u32;
    chunk:  u32;
    chunks: u32;
    alpha:  u32;
    beta:   u32;
    a:      u32;
    a0:     u32;
    a1:     u32;
    a2:     u32;
    a3:     u32;
    astep:  u32;
    b:      u32;
    b0:     u32;
    b1:     u32;
    b2:     u32;
    b3:     u32;
    bstep:  u32;
    y:      u32;
    y0:     u32;
    y1:     u32;
    y2:     u32;
    y3:     u32;
    ystep:  u32;
}
```

push constants in physical elements, mirroring the backend command

| Field | Type | |
| :--- | :--- | :--- |
| `op` | `u32` | operation code |
| `mode` | `u32` | invocation layout |
| `types` | `u32` | storage code of each operand at its shift |
| `number` | `u32` | arithmetic, real or integer |
| `inner` | `u32` | contraction, reduction or plan length |
| `d0` | `u32` | outermost extent |
| `d1` | `u32` | second extent |
| `d2` | `u32` | third extent, product rows |
| `d3` | `u32` | innermost extent, product columns |
| `chunk` | `u32` | inner elements per workgroup in grouped mode, epsilon bits in row mode |
| `chunks` | `u32` | workgroups per output in grouped mode |
| `alpha` | `u32` | bits of the result scale or fill value, binary32 for real and two's complement for integer arithmetic |
| `beta` | `u32` | bits of the previous output scale, encoded like alpha |
| `a` | `u32` | first input offset |
| `a0` | `u32` | first input stride along d0 |
| `a1` | `u32` | first input stride along d1 |
| `a2` | `u32` | first input stride along d2 |
| `a3` | `u32` | first input stride along d3 |
| `astep` | `u32` | first input stride along the inner axis |
| `b` | `u32` | second input offset |
| `b0` | `u32` | second input stride along d0 |
| `b1` | `u32` | second input stride along d1 |
| `b2` | `u32` | second input stride along d2 |
| `b3` | `u32` | second input stride along d3 |
| `bstep` | `u32` | second input stride along the inner axis |
| `y` | `u32` | output offset |
| `y0` | `u32` | output stride along d0 |
| `y1` | `u32` | output stride along d1 |
| `y2` | `u32` | output stride along d2 |
| `y3` | `u32` | output stride along d3 |
| `ystep` | `u32` | output stride per inner chunk, or per row for scatter |

