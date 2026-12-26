[smll](../README.md) / [backend](README.md) / **space**

# smll.backend.space

lower logical iteration spaces into the fixed-rank commands understood by devices

Source: [`src/backend/space.mach`](../../../src/backend/space.mach)

Uses types from [`smll.backend`](../backend.md).

| Type | | |
| :--- | :--- | :--- |
| [`Space`](#space) | `rec` | output axes with operand strides, plus the inner axis of products, reductions and gathers |

| Functions | |
| :--- | :--- |
| [`coalesce`](#coalesce) | drop unit axes, then merge neighbours that every operand walks contiguously, leaving the kept axes alone |
| [`absorb`](#absorb) | move the axes that only the operands have into the inner axis, from the last to the first, where both operands run on |
| [`injective`](#injective) | a destination must address each element once |
| [`emit`](#emit) | emit the trailing four axes per command, looping over any leading axes |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `MAX_RANK` | `usize` | `16` | maximum logical rank before adjacent axes are merged |

## Types

### Space

```mach
pub rec Space {
    rank:  usize;
    dims:  [MAX_RANK]usize;
    y:     [MAX_RANK]usize;
    a:     [MAX_RANK]usize;
    b:     [MAX_RANK]usize;
    inner: usize;
    step:  usize;
    skip:  usize;
    kept:  usize;
}
```

output axes with operand strides, plus the inner axis of products, reductions and gathers

| Field | Type | |
| :--- | :--- | :--- |
| `rank` | `usize` | number of output axes in use |
| `dims` | `[MAX_RANK]usize` | output extents |
| `y` | `[MAX_RANK]usize` | destination strides |
| `a` | `[MAX_RANK]usize` | first operand strides |
| `b` | `[MAX_RANK]usize` | second operand strides |
| `inner` | `usize` | length of the inner axis, zero for elementwise work |
| `step` | `usize` | first operand stride along the inner axis |
| `skip` | `usize` | second operand stride along the inner axis |
| `kept` | `usize` | trailing axes that stay the last axes of the command as they are |

## Functions

### coalesce

```mach
pub fun coalesce(s: *Space)
```

drop unit axes, then merge neighbours that every operand walks contiguously, leaving the kept axes alone

| Parameter | |
| :--- | :--- |
| `s` | logical space to compact in place |

### absorb

```mach
pub fun absorb(s: *Space)
```

move the axes that only the operands have into the inner axis, from the last to the first, where both operands run on

| Parameter | |
| :--- | :--- |
| `s` | product space in which such axes have a destination stride of zero, before it is compacted |

### injective

```mach
pub fun injective(s: *Space) u1
```

a destination must address each element once

| Parameter | |
| :--- | :--- |
| `s` | iteration space constructed from nonoverlapping tensor views |
| **returns** | zero for a broadcast destination |

### emit

```mach
pub fun emit(s: *Space, c: *smll.backend.Command) u1
```

emit the trailing four axes per command, looping over any leading axes

| Parameter | |
| :--- | :--- |
| `s` | logical space, compacted in place |
| `c` | command with buffers, offsets and operation already set |
| **returns** | one when all commands were submitted |

