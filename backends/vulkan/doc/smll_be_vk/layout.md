[smll_be_vk](README.md) / **layout**

# smll_be_vk.layout

shared host and SPIR-V command encoding

Source: [`src/layout.mach`](../../src/layout.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Shape`](#shape) | `rec` | push constants in physical elements, including the batch offsets |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `TILE` | `u32` | `8` | workgroup width and height |
| `PRODUCT` | `u32` | `0` | matrix multiplication |
| `ADD` | `u32` | `1` | elementwise addition |
| `SUB` | `u32` | `2` | elementwise subtraction |
| `MUL` | `u32` | `3` | elementwise multiplication |
| `DIV` | `u32` | `4` | elementwise division |
| `RELU` | `u32` | `5` | rectification |

## Types

### Shape

```mach
pub rec Shape {
    op:    u32;
    rows:  u32;
    cols:  u32;
    inner: u32;
    a:     u32;
    ar:    u32;
    ac:    u32;
    b:     u32;
    br:    u32;
    bc:    u32;
    y:     u32;
}
```

push constants in physical elements, including the batch offsets

| Field | Type | |
| :--- | :--- | :--- |
| `op` | `u32` | operation code |
| `rows` | `u32` | destination height |
| `cols` | `u32` | destination width |
| `inner` | `u32` | contraction length |
| `a` | `u32` | first input offset |
| `ar` | `u32` | first input row stride |
| `ac` | `u32` | first input column stride |
| `b` | `u32` | second input offset |
| `br` | `u32` | second input row stride |
| `bc` | `u32` | second input column stride |
| `y` | `u32` | destination offset |

