[smll](../README.md) / [backend](README.md) / **packing**

# smll.backend.packing

storage layout of packed weights, shared by the packer and every backend

a matrix is stored a row at a time and a row is a run of blocks, each holding GROUP weights under one scale. the last
block of a row is padded with zeros. a block starts with a word holding the bits of its binary32 scale, the largest
magnitude in the block over the zero code, or one for a block of zeros. its codes follow as bytes, lowest byte of
each word first. a weight is its scale times its code less the zero code, rounded half away from zero

eight-bit codes take a byte each, in order. four-bit codes take a nibble each. the first HALF of a block fills the
low nibbles of its bytes in order and the second HALF the high nibbles of the same bytes

Source: [`src/backend/packing.mach`](../../../src/backend/packing.mach)

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `GROUP` | `u32` | `32` | weights sharing one scale |
| `HALF` | `u32` | `GROUP / 2` | values in each nibble plane |
| `BYTE` | `u32` | `8` | bits in a byte |
| `NIBBLE` | `u32` | `4` | bits in a nibble |
| `PER_WORD` | `u32` | `4` | bytes per word |
| `Q4_WORDS` | `u32` | `1 + HALF / PER_WORD` | scale and both nibble planes |
| `Q8_WORDS` | `u32` | `1 + GROUP / PER_WORD` | scale and one byte per weight |
| `Q4_ZERO` | `i32` | `7` | symmetric zero code for four bits |
| `Q8_ZERO` | `i32` | `127` | symmetric zero code for eight bits |
| `LOW` | `u32` | `15` | low nibble mask |
| `FULL` | `u32` | `255` | byte mask |

