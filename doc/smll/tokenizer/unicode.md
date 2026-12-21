[smll](../README.md) / [tokenizer](README.md) / **unicode**

# smll.tokenizer.unicode

unicode character classes for byte-level pre-tokenization. generated from unicode 16.0.0 by demo/gpt2/unicode.py, so change the generator and not this file

Source: [`src/tokenizer/unicode.mach`](../../../src/tokenizer/unicode.mach)

| Functions | |
| :--- | :--- |
| [`letter`](#letter) | whether a codepoint is a letter, general category L |
| [`number`](#number) | whether a codepoint is a number, general category N |
| [`space`](#space) | whether a codepoint has the White_Space property |

---

## Functions

### letter

```mach
pub fun letter(cp: u32) u1
```

whether a codepoint is a letter, general category L

| Parameter | |
| :--- | :--- |
| `cp` | unicode scalar value |
| **returns** | one for a letter |

### number

```mach
pub fun number(cp: u32) u1
```

whether a codepoint is a number, general category N

| Parameter | |
| :--- | :--- |
| `cp` | unicode scalar value |
| **returns** | one for a decimal digit, letter number or other number |

### space

```mach
pub fun space(cp: u32) u1
```

whether a codepoint has the White_Space property

| Parameter | |
| :--- | :--- |
| `cp` | unicode scalar value |
| **returns** | one for whitespace |

