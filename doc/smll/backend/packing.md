[smll](../README.md) / [backend](README.md) / **packing**

# smll.backend.packing

storage layout of packed weights, shared by the packer and every backend

a matrix is stored a row at a time and a row is a run of blocks, each holding GROUP weights under one scale. trailing
padded codes of a partial last block mean nothing (no kernel may read them; activations beyond inner must be zeroed
or omitted). a block starts with a word holding the bits of its binary32 scale, which may be
negative. its codes follow as bytes, lowest byte of each word first. a weight is its scale times its code less the
zero code, so the top code (15 for four bits, standing for +8, and 255 for eight bits, standing for +128) is valid and
decoded by every backend. quant.pack writes positive scales and symmetric codes (-127..127 or -7..7), rounding half
away from zero with a scale of one for a block of zeros; direct block transcoding (such as GGUF Q4_0 and Q8_0) may emit
negative scales and the top code losslessly

eight-bit codes take a byte each, in order. four-bit codes take a nibble each. the first HALF of a block fills the
low nibbles of its bytes in order and the second HALF the high nibbles of the same bytes

int4_min / q4_min shares Q4_WORDS (20 bytes per 32 weights) and the same nibble plane order as int4, with unsigned
4-bit codes (0..15). word 0 packs scale in the low 16 bits ((word \<\< BFLOAT_SHIFT):~f32) and min in the high 16 bits
((word \& BFLOAT_MASK):~f32), both bfloat16 rounded to nearest-even; scale may be negative or zero (for example
Q4_K sub-blocks with sc == 0). each weight decodes as scale * code + min. quant.pack starts from the bfloat16-rounded
range header and tries error-minimizing least-squares refits from tighter lo- and hi-anchored scales, keeping whichever
rounded header gives the lowest squared error. an equal-weight block uses scale = 1.0,
all codes 0, and min = bfloat(w). trailing padded codes of a partial last block mean nothing and no kernel may read
them; activations beyond inner must be zeroed or omitted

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
| `BFLOAT_SHIFT` | `u32` | `16` | shift placing low bfloat16 scale at binary32 high half |
| `BFLOAT_MASK` | `u32` | `0xffff0000` | mask isolating high bfloat16 min as binary32 |

