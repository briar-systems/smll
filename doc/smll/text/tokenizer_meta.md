[smll](../README.md) / [text](README.md) / **tokenizer_meta**

# smll.text.tokenizer_meta

shared GGUF tokenizer metadata helpers and Specials record

Source: [`src/text/tokenizer_meta.mach`](../../../src/text/tokenizer_meta.mach)

Uses types from [`smll.format.gguf`](../format/gguf.md).

| Type | | |
| :--- | :--- | :--- |
| [`Specials`](#specials) | `rec` | special token ids and framing flags from a GGUF file |

| Functions | |
| :--- | :--- |
| [`reset_specials`](#reset_specials) | reset a Specials record to empty ids and default framing flags |
| [`parse_byte_token`](#parse_byte_token) | parse a GGUF byte token of the form "\<0xXX>" into its byte value |
| [`check_false_bool`](#check_false_bool) | require an optional GGUF boolean key to be absent or false |
| [`check_normalizers`](#check_normalizers) | reject unsupported GGUF tokenizer normalization flags and non-empty precompiled_charsmap |
| [`load_types`](#load_types) | read optional tokenizer.ggml.token_type into kinds, defaulting every entry to KIND_NORMAL |
| [`load_id`](#load_id) | read an optional u32 token id metadata key and check that it lies below n_tokens |
| [`load_bool`](#load_bool) | read an optional boolean metadata key |
| [`load_specials`](#load_specials) | read bos, eos, unk token ids and add_bos/add_eos flags from GGUF metadata into out |

---

## Types

### Specials

```mach
pub rec Specials {
    bos:     opt[usize];
    eos:     opt[usize];
    unk:     opt[usize];
    add_bos: u1;
    add_eos: u1;
}
```

special token ids and framing flags from a GGUF file. ids the file omits are none

## Functions

### reset_specials

```mach
pub fun reset_specials(out: *Specials, add_bos: u1)
```

reset a Specials record to empty ids and default framing flags

| Parameter | |
| :--- | :--- |
| `out` | optional destination (ignored when nil) |
| `add_bos` | default value for add_bos |

### parse_byte_token

```mach
pub fun parse_byte_token(s: *u8, len: usize, out: *u8) u1
```

parse a GGUF byte token of the form "\<0xXX>" into its byte value

| Parameter | |
| :--- | :--- |
| `s` | token text bytes |
| `len` | byte length of s |
| `out` | receives the decoded byte when parsing succeeds |
| **returns** | one on success, zero when s is malformed |

### check_false_bool

```mach
pub fun check_false_bool(f: *smll.format.gguf.File, key: *u8) err[smll.format.gguf.Error]
```

require an optional GGUF boolean key to be absent or false

| Parameter | |
| :--- | :--- |
| `f` | open GGUF file |
| `key` | metadata key name |
| **returns** | ok when absent or false, or gguf.Error.format on a wrong type or true value |

### check_normalizers

```mach
pub fun check_normalizers(f: *smll.format.gguf.File) err[smll.format.gguf.Error]
```

reject unsupported GGUF tokenizer normalization flags and non-empty precompiled_charsmap

| Parameter | |
| :--- | :--- |
| `f` | open GGUF file |
| **returns** | ok when no unsupported normalizers are enabled, or gguf.Error.format otherwise |

### load_types

```mach
pub fun load_types(alloc: *std.allocator.Allocator, f: *smll.format.gguf.File, kinds: *u8, n_tokens: usize) err[smll.format.gguf.Error]
```

read optional tokenizer.ggml.token_type into kinds, defaulting every entry to KIND_NORMAL

| Parameter | |
| :--- | :--- |
| `alloc` | allocator for temporary int32 staging storage |
| `f` | open GGUF file |
| `kinds` | destination buffer of length n_tokens |
| `n_tokens` | expected number of tokens |
| **returns** | ok on success, shape on count mismatch, format on bad type or value, or read/allocation error |

### load_id

```mach
pub fun load_id(f: *smll.format.gguf.File, key: *u8, n_tokens: usize, out: *opt[usize]) err[smll.format.gguf.Error]
```

read an optional u32 token id metadata key and check that it lies below n_tokens

| Parameter | |
| :--- | :--- |
| `f` | open GGUF file |
| `key` | metadata key name |
| `n_tokens` | vocabulary size upper bound |
| `out` | destination updated when key is present |
| **returns** | ok when absent or valid, or gguf.Error.format on wrong type or out-of-range id |

### load_bool

```mach
pub fun load_bool(f: *smll.format.gguf.File, key: *u8, out: *u1) err[smll.format.gguf.Error]
```

read an optional boolean metadata key

| Parameter | |
| :--- | :--- |
| `f` | open GGUF file |
| `key` | metadata key name |
| `out` | destination updated when key is present |
| **returns** | ok when absent or valid, or gguf.Error.format on wrong type |

### load_specials

```mach
pub fun load_specials(f: *smll.format.gguf.File, n_tokens: usize, out: *Specials) err[smll.format.gguf.Error]
```

read bos, eos, unk token ids and add_bos/add_eos flags from GGUF metadata into out

| Parameter | |
| :--- | :--- |
| `f` | open GGUF file |
| `n_tokens` | vocabulary size upper bound |
| `out` | destination Specials record holding any defaults prior to loading |
| **returns** | ok on success, or gguf.Error.format on the first invalid field |

