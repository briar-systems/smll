[smll](../README.md) / [tokenizer](README.md) / **unicode**

# smll.tokenizer.unicode

unicode character tables for pre-tokenization. generated from unicode 16.0.0 and tokenizers 0.23.3 by demo/gpt2/unicode.py, so change the generator and not this file

Source: [`src/tokenizer/unicode.mach`](../../../src/tokenizer/unicode.mach)

| Functions | |
| :--- | :--- |
| [`letter`](#letter) | whether a codepoint is a letter, general category L |
| [`number`](#number) | whether a codepoint is a number, general category N |
| [`space`](#space) | whether a codepoint has the White_Space property |
| [`control`](#control) | whether BERT's normalizer deletes a codepoint: a control other than tab, line feed and carriage return, a format character, a private use character, zero or the replacement character |
| [`punctuation`](#punctuation) | whether BERT's pre-tokenizer makes a codepoint a word of its own: ASCII punctuation and symbols, and the punctuation categories |
| [`ideograph`](#ideograph) | whether BERT's normalizer sets a codepoint apart as a word of its own: the CJK ideograph blocks |
| [`fold`](#fold) | what an uncased BERT normalizer makes of one codepoint: decomposed, its accents dropped, then lowercased |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `FOLD_LIMIT` | `usize` | `3` | the most codepoints one character folds to |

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

### control

```mach
pub fun control(cp: u32) u1
```

whether BERT's normalizer deletes a codepoint: a control other than tab, line feed and carriage return, a format
character, a private use character, zero or the replacement character

| Parameter | |
| :--- | :--- |
| `cp` | unicode scalar value |
| **returns** | one for a deleted character |

### punctuation

```mach
pub fun punctuation(cp: u32) u1
```

whether BERT's pre-tokenizer makes a codepoint a word of its own: ASCII punctuation and symbols, and the
punctuation categories

| Parameter | |
| :--- | :--- |
| `cp` | unicode scalar value |
| **returns** | one for punctuation |

### ideograph

```mach
pub fun ideograph(cp: u32) u1
```

whether BERT's normalizer sets a codepoint apart as a word of its own: the CJK ideograph blocks

| Parameter | |
| :--- | :--- |
| `cp` | unicode scalar value |
| **returns** | one for an ideograph |

### fold

```mach
pub fun fold(cp: u32, out: *[FOLD_LIMIT]u32) usize
```

what an uncased BERT normalizer makes of one codepoint: decomposed, its accents dropped, then lowercased

| Parameter | |
| :--- | :--- |
| `cp` | unicode scalar value |
| `out` | receives the codepoints it becomes |
| **returns** | how many, zero for a character that is dropped |

