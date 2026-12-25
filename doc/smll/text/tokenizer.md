[smll](../README.md) / [text](README.md) / **tokenizer**

# smll.text.tokenizer

byte-level BPE tokenizer compatible with GPT-2, Llama 3 and SmolLM2

Source: [`src/text/tokenizer.mach`](../../../src/text/tokenizer.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Pattern`](#pattern) | `rec` | pre-tokenization rules describing one byte-level BPE family |
| [`Tokenizer`](#tokenizer) | `rec` | a loaded vocabulary, its ranked merges and the scratch state of one encode call |

| Functions | |
| :--- | :--- |
| [`parse`](#parse) | build a tokenizer from the text of vocab.json and merges.txt |
| [`load`](#load) | read vocab.json and merges.txt from regular files of at most 256 MiB each |
| [`dnit`](#dnit) | release every table |
| [`count`](#count) | number of tokens in the vocabulary |
| [`find`](#find) | look a token up by its exact bytes |
| [`from_tokens`](#from_tokens) | build a tokenizer from pre-loaded token slices and kinds, unspelling KIND_NORMAL tokens from GPT-2's byte alphabet |
| [`add_merge`](#add_merge) | register one space-separated merge rule spelled in GPT-2's byte alphabet, keeping the first rank for repeated pairs |
| [`special`](#special) | make encode emit a token whole wherever text spells it, as Hugging Face does for \<\|endoftext\|> |
| [`append`](#append) | add tokens a vocabulary leaves to its tokenizer.json, whose added_tokens follow it, and make them special |
| [`isolate_digits`](#isolate_digits) | make encode cut every number character into a pre-token of its own before the byte-level pattern applies, as Hugging Face's Digits pre-tokenizer with individual digits does |
| [`encode`](#encode) | append the token ids of text |
| [`decode`](#decode) | append the bytes that token ids spell |
| [`init_bytes`](#init_bytes) | initialize a lossless vocabulary with one token per byte and no merges |
| [`train_bpe`](#train_bpe) | train byte-pair merges on the same word boundaries used during encoding |
| [`save`](#save) | write the byte alphabet and ranked merges in GPT-2 format |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `KIND_NORMAL` | `u8` | `1` |  |
| `KIND_UNKNOWN` | `u8` | `2` |  |
| `KIND_CONTROL` | `u8` | `3` |  |
| `KIND_USER_DEFINED` | `u8` | `4` |  |
| `KIND_UNUSED` | `u8` | `5` |  |
| `KIND_BYTE` | `u8` | `6` |  |
| `GPT2` | `Pattern` | `Pattern{...}` |  |
| `SMOLLM` | `Pattern` | `Pattern{...}` |  |
| `QWEN2` | `Pattern` | `Pattern{...}` |  |
| `LLAMA3` | `Pattern` | `Pattern{...}` |  |

## Types

### Pattern

```mach
pub rec Pattern {
    apart:               u1;
    fold_contractions:   u1;
    any_prefix:          u1;
    digit_limit:         usize;
    space_before_number: u1;
    newline_runs:        u1;
    ignore_merges:       u1;
}
```

pre-tokenization rules describing one byte-level BPE family

| Field | Type | |
| :--- | :--- | :--- |
| `apart` | `u1` | split every number character into its own pre-token first |
| `fold_contractions` | `u1` | match English contractions case-insensitively (including U+017F) |
| `any_prefix` | `u1` | allow any non-CR/LF/letter/number character to open a word |
| `digit_limit` | `usize` | maximum number characters per numeric pre-token (zero means unlimited) |
| `space_before_number` | `u1` | allow a leading ASCII space to join a number run |
| `newline_runs` | `u1` | group trailing CR/LF with punctuation and whitespace runs |
| `ignore_merges` | `u1` | emit a whole pre-token directly when it matches a normal vocabulary token |

### Tokenizer

```mach
pub rec Tokenizer {
    alloc:         std.allocator.Allocator;
    pool:          *u8;
    capacity:      usize;
    spans:         *Span;
    count:         usize;
    index:         std.collections.map.MapBy[Piece, usize];
    merges:        std.collections.map.Map[Pair, Merge];
    base:          [BYTES]usize;
    specials:      Vector[usize];
    special_first: [4]u64;
    types:         *u8;
    pattern:       Pattern;
    word:          Vector[Symbol];
    queue:         std.collections.heap.Heap[Entry, std.collections.heap.Min];
    touched:       Vector[usize];
}
```

a loaded vocabulary, its ranked merges and the scratch state of one encode call. keep its address stable

| Field | Type | |
| :--- | :--- | :--- |
| `alloc` | `std.allocator.Allocator` | page allocator behind every table |
| `pool` | `*u8` | bytes of every token back to back |
| `capacity` | `usize` | allocated size of pool |
| `spans` | `*Span` | location of each token in pool, by id |
| `count` | `usize` | number of tokens |
| `index` | `std.collections.map.MapBy[Piece, usize]` | token id by its exact bytes |
| `merges` | `std.collections.map.Map[Pair, Merge]` | rank and result of every mergeable pair |
| `base` | `[BYTES]usize` | token id of each single byte, ABSENT for a byte the vocabulary has no token for |
| `specials` | `Vector[usize]` | ids matched whole in text before pre-tokenization |
| `special_first` | `[4]u64` | 256-bit bitmap of first bytes of specials |
| `types` | `*u8` | per-token kind when built from GGUF, nil for legacy APIs |
| `pattern` | `Pattern` | pre-tokenization rules |
| `word` | `Vector[Symbol]` | symbols of the word being merged |
| `queue` | `std.collections.heap.Heap[Entry, std.collections.heap.Min]` | pending merges of that word |
| `touched` | `Vector[usize]` | symbols whose pair changed in the current round |

## Functions

### parse

```mach
pub fun parse(tok: *Tokenizer, vocab: *u8, vocab_length: usize, merges: *u8, merges_length: usize) u1
```

build a tokenizer from the text of vocab.json and merges.txt

| Parameter | |
| :--- | :--- |
| `tok` | uninitialized destination |
| `vocab` | JSON object mapping each token, spelled in GPT-2's byte alphabet, to a dense id. one token may be the empty string |
| `vocab_length` | number of vocab bytes |
| `merges` | one space-separated pair per line in rank order, after an optional #version line |
| `merges_length` | number of merges bytes |
| **returns** | one on success, zero with nothing held when the files are malformed or a merge names an unknown token |

### load

```mach
pub fun load(tok: *Tokenizer, vocab: Path, merges: Path) u1
```

read vocab.json and merges.txt from regular files of at most 256 MiB each

| Parameter | |
| :--- | :--- |
| `tok` | uninitialized destination |
| `vocab` | path of vocab.json |
| `merges` | path of merges.txt |
| **returns** | one on success, zero with nothing held when a file cannot be read or parse refuses it |

### dnit

```mach
pub fun dnit(tok: *Tokenizer)
```

release every table

| Parameter | |
| :--- | :--- |
| `tok` | initialized tokenizer |

### count

```mach
pub fun count(tok: *Tokenizer) usize
```

number of tokens in the vocabulary

| Parameter | |
| :--- | :--- |
| `tok` | loaded tokenizer |
| **returns** | one more than the largest id |

### find

```mach
pub fun find(tok: *Tokenizer, token: *u8, length: usize, id: *usize) u1
```

look a token up by its exact bytes

| Parameter | |
| :--- | :--- |
| `tok` | loaded tokenizer |
| `token` | token bytes, such as \<\|endoftext\|> |
| `length` | number of token bytes |
| `id` | receives the token id |
| **returns** | one when the vocabulary holds the token |

### from_tokens

```mach
pub fun from_tokens(
    tok: *Tokenizer,
    raw: *u8,
    raw_len: usize,
    offsets: *usize,
    lengths: *usize,
    kinds: *u8,
    total: usize,
    pattern: Pattern,
    oom: *u1,
) u1
```

build a tokenizer from pre-loaded token slices and kinds, unspelling KIND_NORMAL tokens from GPT-2's byte alphabet

| Parameter | |
| :--- | :--- |
| `tok` | destination, reset on entry and released with dnit on success |
| `raw` | backing buffer containing every token's raw bytes (may be nil when raw_len is zero) |
| `raw_len` | byte length of raw |
| `offsets` | per-token start offset inside raw |
| `lengths` | per-token byte length inside raw |
| `kinds` | per-token KIND_* value |
| `total` | number of tokens |
| `pattern` | pre-tokenization rules |
| `oom` | optional flag set to one on allocation failure and zero otherwise |
| **returns** | one on success, zero with nothing held on failure |

### add_merge

```mach
pub fun add_merge(tok: *Tokenizer, text: *u8, length: usize, rank: usize, oom: *u1) u1
```

register one space-separated merge rule spelled in GPT-2's byte alphabet, keeping the first rank for repeated pairs

| Parameter | |
| :--- | :--- |
| `tok` | initialized tokenizer built with from_tokens |
| `text` | raw merge string "\<left> \<right>" |
| `length` | byte length of text |
| `rank` | merge rank (lower merges first) |
| `oom` | optional flag set to one on allocation failure and zero otherwise |
| **returns** | one on success, zero when the rule is malformed, references non-normal tokens or allocation fails |

### special

```mach
pub fun special(tok: *Tokenizer, token: *u8, length: usize) u1
```

make encode emit a token whole wherever text spells it, as Hugging Face does for \<|endoftext|>

| Parameter | |
| :--- | :--- |
| `tok` | loaded tokenizer |
| `token` | bytes of a token in the vocabulary |
| `length` | number of token bytes |
| **returns** | one on success, zero when the vocabulary lacks the token, the token is empty or allocation fails |

### append

```mach
pub fun append(tok: *Tokenizer, texts: **u8, count: usize) u1
```

add tokens a vocabulary leaves to its tokenizer.json, whose added_tokens follow it, and make them special

| Parameter | |
| :--- | :--- |
| `tok` | tokenizer from vocab.json and merges.txt |
| `texts` | count tokens as strings in the order of their ids, the first taking the id count(tok) gives now |
| `count` | positive number of tokens |
| **returns** | one on success, zero with tok unchanged for an empty token, one the vocabulary holds, a tokenizer built from GGUF or a failed allocation |

### isolate_digits

```mach
pub fun isolate_digits(tok: *Tokenizer)
```

make encode cut every number character into a pre-token of its own before the byte-level pattern applies, as
Hugging Face's Digits pre-tokenizer with individual digits does

| Parameter | |
| :--- | :--- |
| `tok` | loaded tokenizer |

### encode

```mach
pub fun encode(tok: *Tokenizer, text: *u8, length: usize, out: *Vector[usize]) u1
```

append the token ids of text. one tokenizer serves one encode call at a time

| Parameter | |
| :--- | :--- |
| `tok` | loaded tokenizer |
| `text` | bytes to encode, normally UTF-8 |
| `length` | number of text bytes |
| `out` | caller-owned vector that receives the ids |
| **returns** | one on success, zero with out unchanged on allocation failure |

### decode

```mach
pub fun decode(tok: *Tokenizer, ids: *usize, count: usize, out: *Vector[u8]) u1
```

append the bytes that token ids spell. a split character leaves bytes that are not valid UTF-8 on their own

| Parameter | |
| :--- | :--- |
| `tok` | loaded tokenizer |
| `ids` | token ids to decode |
| `count` | number of ids |
| `out` | caller-owned vector that receives the bytes |
| **returns** | one on success, zero with out unchanged for an id outside the vocabulary or on allocation failure |

### init_bytes

```mach
pub fun init_bytes(tok: *Tokenizer) u1
```

initialize a lossless vocabulary with one token per byte and no merges

| Parameter | |
| :--- | :--- |
| `tok` | uninitialized destination, released with dnit |
| **returns** | one on success |

### train_bpe

```mach
pub fun train_bpe(tok: *Tokenizer, text: *u8, length: usize, target: usize) u1
```

train byte-pair merges on the same word boundaries used during encoding

scans the remaining symbols once per merge. stops when no pair repeats

| Parameter | |
| :--- | :--- |
| `tok` | uninitialized destination, released with dnit |
| `text` | training bytes, borrowed only for this call |
| `length` | byte count, including any embedded zero bytes |
| `target` | maximum vocabulary size, at least 256 |
| **returns** | one on success, zero with nothing held on failure |

### save

```mach
pub fun save(tok: *Tokenizer, vocab: Path, merges: Path) u1
```

write the byte alphabet and ranked merges in GPT-2 format

each file is replaced atomically. special tokens and digit splitting are runtime options

| Parameter | |
| :--- | :--- |
| `tok` | trained or loaded vocabulary |
| `vocab` | vocabulary JSON destination |
| `merges` | merge list destination |
| **returns** | one when both files were saved |

