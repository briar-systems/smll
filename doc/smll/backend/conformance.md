[smll](../README.md) / [backend](README.md) / **conformance**

# smll.backend.conformance

checks that a device computes what smll.backend says, for the authors of backends

a case is one command, its operands and how they lie in storage. check runs it in every combination of precisions the
device supports and compares the whole storage of its outputs with the scalar reference, so an element written outside
a view is found as well. run does so for the shared cases and then checks transfers, order and refusals. a backend adds
cases of its own for the sizes at which its kernels change, and needs no other code for them

most operands are small whole numbers, so that sums of products are exact in binary32 in any order. a result may
differ by the slack of its operation alone, and is then rounded to the precision it is stored in

Source: [`src/backend/conformance.mach`](../../../src/backend/conformance.mach)

Uses types from [`smll.backend`](../backend.md).

| Type | | |
| :--- | :--- | :--- |
| [`Order`](#order) | `tag` | order in which the axes of an operand lie in storage, the nearest elements last |
| [`Sharing`](#sharing) | `tag` | which buffers the operands of a command take |
| [`Operand`](#operand) | `rec` | how one operand lies in storage and what it holds |
| [`Case`](#case) | `rec` | one command to check, in every mix of precisions unless it is large |
| [`Precisions`](#precisions) | `rec` | storage of the operands of a command |
| [`Mismatch`](#mismatch) | `rec` | an output element that is wrong |
| [`Verdict`](#verdict) | `tag` | what became of one check |
| [`Outcome`](#outcome) | `rec` | one finished check |
| [`Suite`](#suite) | `rec` | a device under test and what was found so far |

| Functions | |
| :--- | :--- |
| [`positive`](#positive) | divisors and square roots, all positive |
| [`fraction`](#fraction) | fractions between minus and plus four, where curves bend |
| [`special`](#special) | numbers among infinities and nan |
| [`hiding`](#hiding) | numbers among stretches of negative infinity, which hide the elements of a row |
| [`check`](#check) | check one case in every combination of precisions the device supports |
| [`convolutions`](#convolutions) | check one convolution as the command for each of its three operands, and the first two with a bias |
| [`poolings`](#poolings) | check one pooling and the gradient of its image |
| [`run`](#run) | check the shared cases and sequences |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `AXES` | `usize` | `B.RANK + 1` | output axes and the axis a view steps along |

## Types

### Order

```mach
pub tag Order: u8 {
    plain;
    swapped;
    channels;
    reversed;
}
```

order in which the axes of an operand lie in storage, the nearest elements last

| Case | Payload | |
| :--- | :--- | :--- |
| `plain` |  | as the command counts them, stepping along the inner axis innermost |
| `swapped` |  | the inner axis outside the last two output axes, as in a transposed matrix |
| `channels` |  | the second axis innermost, as in an image with channels last |
| `reversed` |  | the first axis innermost. rows a command needs whole stay so |

### Sharing

```mach
pub tag Sharing: u8 {
    apart;
    joint;
    over;
}
```

which buffers the operands of a command take

| Case | Payload | |
| :--- | :--- | :--- |
| `apart` |  | one for each operand |
| `joint` |  | one for both inputs and the output, each in a part of its own |
| `over` |  | the output replaces the first operand, which lies as the output does |

### Operand

```mach
pub rec Operand {
    order:  Order;
    repeat: [AXES]u1;
    at:     usize;
    skip:   usize;
    gap:    usize;
    value:  fun(usize) f64;
}
```

how one operand lies in storage and what it holds

| Field | Type | |
| :--- | :--- | :--- |
| `order` | `Order` | axes from the farthest to the nearest elements |
| `repeat` | `[AXES]u1` | output axes, and after them the inner axis, along which the operand repeats one element |
| `at` | `usize` | elements before the first |
| `skip` | `usize` | elements skipped between neighbours, which rows a command needs whole leave out |
| `gap` | `usize` | elements skipped after each run along an axis |
| `value` | `fun(usize) f64` | element at an index of the storage, nil for small whole numbers |

### Case

```mach
pub rec Case {
    name:    *u8;
    kind:    smll.backend.Kind;
    dims:    [B.RANK]usize;
    inner:   usize;
    a:       Operand;
    b:       Operand;
    y:       Operand;
    more:    u1;
    rounds:  u1;
    sharing: Sharing;
    alpha:   f64;
    beta:    f64;
    saved:   u1;
    grads:   u8;
}
```

one command to check, in every mix of precisions unless it is large

| Field | Type | |
| :--- | :--- | :--- |
| `name` | `*u8` | what the case reaches |
| `kind` | `smll.backend.Kind` | command family. the runner fills in the advances of a window |
| `dims` | `[B.RANK]usize` | output extents, taken from the shape for a convolution or pooling |
| `inner` | `usize` | width of a product, reduction or row |
| `a` | `Operand` | first operand |
| `b` | `Operand` | second operand, whose values the runner chooses for indices, labels and packed weights |
| `y` | `Operand` | output |
| `more` | `u1` | whether a softmax has terms, and a convolution a bias |
| `rounds` | `u1` | whether the values give sums that binary32 rounds, which allows results the slack of a rounded one |
| `sharing` | `Sharing` | which buffers the operands take. operands that share one have one precision |
| `alpha` | `f64` | result scale |
| `beta` | `f64` | previous output scale |
| `saved` | `u1` | whether sdpa writes lse or sdpa_grad reads precomputed lse |
| `grads` | `u8` | bitmask of sdpa_grad outputs written (1 dQ, 2 dK, 4 dV, zero means all) |

### Precisions

```mach
pub rec Precisions {
    y: smll.backend.DType;
    a: smll.backend.DType;
    b: smll.backend.DType;
}
```

storage of the operands of a command

| Field | Type | |
| :--- | :--- | :--- |
| `y` | `smll.backend.DType` | output |
| `a` | `smll.backend.DType` | first operand |
| `b` | `smll.backend.DType` | second operand |

### Mismatch

```mach
pub rec Mismatch {
    output: usize;
    index:  usize;
    want:   f64;
    got:    f64;
}
```

an output element that is wrong

| Field | Type | |
| :--- | :--- | :--- |
| `output` | `usize` | zero for y, and one more than its index for an extra output |
| `index` | `usize` | element of the storage |
| `want` | `f64` | reference |
| `got` | `f64` | what the device left |

### Verdict

```mach
pub tag Verdict: u8 {
    passed;
    unsupported;
    refused;
    mismatch: Mismatch;
    broken;
}
```

what became of one check

| Case | Payload | |
| :--- | :--- | :--- |
| `passed` |  | the device agrees with the reference |
| `unsupported` |  | the device does not claim the command, which is no failure |
| `refused` |  | the device claims the command and does not run it |
| `mismatch` | `Mismatch` | first wrong element |
| `broken` |  | an allocation or transfer failed, or the case is none a command can hold |

### Outcome

```mach
pub rec Outcome {
    name:       *u8;
    case:       *Case;
    precisions: Precisions;
    verdict:    Verdict;
}
```

one finished check

| Field | Type | |
| :--- | :--- | :--- |
| `name` | `*u8` | case or sequence |
| `case` | `*Case` | the case, nil for a sequence |
| `precisions` | `Precisions` | storage of the operands |
| `verdict` | `Verdict` | what became of it |

### Suite

```mach
pub rec Suite {
    device:      *smll.backend.Device;
    alloc:       *std.allocator.Allocator;
    note:        fun(ptr, *Outcome);
    context:     ptr;
    passed:      usize;
    unsupported: usize;
    failed:      usize;
}
```

a device under test and what was found so far

| Field | Type | |
| :--- | :--- | :--- |
| `device` | `*smll.backend.Device` | open device |
| `alloc` | `*std.allocator.Allocator` | allocator for operands and for what the device keeps of a buffer |
| `note` | `fun(ptr, *Outcome)` | told of every outcome, nil for the counts alone |
| `context` | `ptr` | first argument of note |
| `passed` | `usize` | checks that agree |
| `unsupported` | `usize` | checks the device does not claim |
| `failed` | `usize` | every other check |

## Functions

### positive

```mach
pub fun positive(i: usize) f64
```

divisors and square roots, all positive

| Parameter | |
| :--- | :--- |
| `i` | index in the storage |
| **returns** | one to seven |

### fraction

```mach
pub fun fraction(i: usize) f64
```

fractions between minus and plus four, where curves bend

| Parameter | |
| :--- | :--- |
| `i` | index in the storage |
| **returns** | multiple of an eighth |

### special

```mach
pub fun special(i: usize) f64
```

numbers among infinities and nan

| Parameter | |
| :--- | :--- |
| `i` | index in the storage |
| **returns** | a fraction, or a special value at about one index in ten |

### hiding

```mach
pub fun hiding(i: usize) f64
```

numbers among stretches of negative infinity, which hide the elements of a row

| Parameter | |
| :--- | :--- |
| `i` | index in the storage |
| **returns** | a fraction or negative infinity |

### check

```mach
pub fun check(s: *Suite, c: *Case)
```

check one case in every combination of precisions the device supports

| Parameter | |
| :--- | :--- |
| `s` | device under test |
| `c` | case |

### convolutions

```mach
pub fun convolutions(s: *Suite, c: *Case)
```

check one convolution as the command for each of its three operands, and the first two with a bias

| Parameter | |
| :--- | :--- |
| `s` | device under test |
| `c` | case whose kind is a convolution of any target |

### poolings

```mach
pub fun poolings(s: *Suite, c: *Case)
```

check one pooling and the gradient of its image

| Parameter | |
| :--- | :--- |
| `s` | device under test |
| `c` | case whose kind is a pooling of any target |

### run

```mach
pub fun run(s: *Suite) u1
```

check the shared cases and sequences

| Parameter | |
| :--- | :--- |
| `s` | device under test |
| **returns** | one when nothing failed. the counts and the outcomes noted say which operations the device does not claim |

