[smll](README.md) / **sentencepiece**

# smll.sentencepiece

SentencePiece tokenizer loaded from GGUF v3 (Llama score-based and merge-rank variants)

Source: [`src/sentencepiece.mach`](../../src/sentencepiece.mach)

Uses types from [`smll.gguf`](gguf.md).

| Type | | |
| :--- | :--- | :--- |
| [`Specials`](#specials) | `rec` | special token ids and framing flags from a GGUF file |
| [`SentencePiece`](#sentencepiece) | `rec` | a loaded SentencePiece vocabulary and the scratch state of one encode call |

| Functions | |
| :--- | :--- |
| [`dnit`](#dnit) | release every table |
| [`count`](#count) | number of tokens in the vocabulary |
| [`find`](#find) | look a token up by its exact bytes |
| [`special`](#special) | make encode emit a token whole wherever text spells it, promoting TOK_NORMAL to TOK_USER_DEFINED |
| [`load_gguf`](#load_gguf) | load a SentencePiece tokenizer from an open GGUF v3 file |
| [`encode`](#encode) | append the token ids of text |
| [`decode`](#decode) | append the bytes that token ids spell, mapping U+2581 to space and stripping a leading space when add_space_prefix is set |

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

### SentencePiece

```mach
pub rec SentencePiece {
    alloc:            std.allocator.Allocator;
    pool:             *u8;
    capacity:         usize;
    spans:            *Span;
    count:            usize;
    index:            std.collections.map.MapBy[Piece, usize];
    scores:           *f32;
    merges:           std.collections.map.Map[Pair, usize];
    by_rank:          u1;
    base:             [BYTES]usize;
    types:            *u8;
    specials:         Vector[usize];
    special_first:    [4]u64;
    add_space_prefix: u1;
    unk:              opt[usize];
    text:             Vector[u8];
    syms:             Vector[Sym];
    queue:            std.collections.heap.HeapBy[Entry];
}
```

a loaded SentencePiece vocabulary and the scratch state of one encode call. keep its address stable

| Field | Type | |
| :--- | :--- | :--- |
| `alloc` | `std.allocator.Allocator` | page allocator behind every table |
| `pool` | `*u8` | bytes of every token back to back |
| `capacity` | `usize` | allocated size of pool |
| `spans` | `*Span` | location of each token in pool, by id |
| `count` | `usize` | number of tokens |
| `index` | `std.collections.map.MapBy[Piece, usize]` | token id by its exact bytes |
| `scores` | `*f32` | per-token scores (nil when merging by rank) |
| `merges` | `std.collections.map.Map[Pair, usize]` | rank of each mergeable pair when scores are absent or all equal |
| `by_rank` | `u1` | one when merges drive bigram priority instead of scores |
| `base` | `[BYTES]usize` | token id of each single byte, ABSENT when absent |
| `types` | `*u8` | per-token GGUF token_type values |
| `specials` | `Vector[usize]` | ids matched whole in text before SentencePiece encoding |
| `special_first` | `[4]u64` | 256-bit bitmap of first bytes of specials |
| `add_space_prefix` | `u1` | whether encode prepends and decode strips a leading space |
| `unk` | `opt[usize]` | unknown token id from metadata, when present |
| `text` | `Vector[u8]` | escaped scratch text of the current stretch |
| `syms` | `Vector[Sym]` | symbols of the current stretch |
| `queue` | `std.collections.heap.HeapBy[Entry]` | pending bigram merges |

## Functions

### dnit

```mach
pub fun dnit(sp: *SentencePiece)
```

release every table

| Parameter | |
| :--- | :--- |
| `sp` | initialized SentencePiece tokenizer |

### count

```mach
pub fun count(sp: *SentencePiece) usize
```

number of tokens in the vocabulary

| Parameter | |
| :--- | :--- |
| `sp` | loaded tokenizer |
| **returns** | one more than the largest id |

### find

```mach
pub fun find(sp: *SentencePiece, token: *u8, length: usize, id: *usize) u1
```

look a token up by its exact bytes

| Parameter | |
| :--- | :--- |
| `sp` | loaded tokenizer |
| `token` | token bytes |
| `length` | number of token bytes |
| `id` | receives the token id |
| **returns** | one when the vocabulary holds the token |

### special

```mach
pub fun special(sp: *SentencePiece, token: *u8, length: usize) u1
```

make encode emit a token whole wherever text spells it, promoting TOK_NORMAL to TOK_USER_DEFINED

| Parameter | |
| :--- | :--- |
| `sp` | loaded tokenizer |
| `token` | bytes of a token in the vocabulary |
| `length` | number of token bytes |
| **returns** | one on success, zero when the vocabulary lacks the token, the token is empty or allocation fails |

### load_gguf

```mach
pub fun load_gguf(sp: *SentencePiece, f: *smll.gguf.File, out_specials: *Specials) err[smll.gguf.Error]
```

load a SentencePiece tokenizer from an open GGUF v3 file

accepts tokenizer.ggml.model "llama" with pre-tokenizer absent or "default". when
tokenizer.ggml.scores is absent or all equal, falls back to tokenizer.ggml.merges rank order.
writes out_specials only on success; omitted ids remain none

| Parameter | |
| :--- | :--- |
| `sp` | destination, reset on entry and released with dnit on success |
| `f` | open GGUF file holding tokenizer.ggml.* metadata |
| `out_specials` | optional destination receiving BOS, EOS, UNK and add_bos/add_eos flags |
| **returns** | ok on success, or the gguf.Error explaining the refusal with nothing held |

### encode

```mach
pub fun encode(sp: *SentencePiece, text: *u8, length: usize, out: *Vector[usize]) u1
```

append the token ids of text. one tokenizer serves one encode call at a time

| Parameter | |
| :--- | :--- |
| `sp` | loaded tokenizer |
| `text` | bytes to encode, normally UTF-8 |
| `length` | number of text bytes |
| `out` | caller-owned vector that receives the ids |
| **returns** | one on success, zero with out unchanged on allocation failure |

### decode

```mach
pub fun decode(sp: *SentencePiece, ids: *usize, count: usize, out: *Vector[u8]) u1
```

append the bytes that token ids spell, mapping U+2581 to space and stripping a leading space when add_space_prefix is set

| Parameter | |
| :--- | :--- |
| `sp` | loaded tokenizer |
| `ids` | token ids to decode |
| `count` | number of ids |
| `out` | caller-owned vector that receives the bytes |
| **returns** | one on success, zero with out unchanged for an id outside the vocabulary or on allocation failure |

