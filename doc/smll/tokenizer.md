[smll](README.md) / **tokenizer**

# smll.tokenizer

byte-level BPE tokenizer compatible with GPT-2, read from a Hugging Face vocab.json and merges.txt

Source: [`src/tokenizer.mach`](../../src/tokenizer.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Tokenizer`](#tokenizer) | `rec` | a loaded vocabulary, its ranked merges and the scratch state of one encode call |

| Functions | |
| :--- | :--- |
| [`parse`](#parse) | build a tokenizer from the text of vocab.json and merges.txt |
| [`load`](#load) | read vocab.json and merges.txt from regular files of at most 256 MiB each |
| [`dnit`](#dnit) | release every table |
| [`count`](#count) | number of tokens in the vocabulary |
| [`find`](#find) | look a token up by its exact bytes |
| [`special`](#special) | make encode emit a token whole wherever text spells it, as Hugging Face does for \<\|endoftext\|> |
| [`isolate_digits`](#isolate_digits) | make encode cut every number character into a pre-token of its own before the byte-level pattern applies, as Hugging Face's Digits pre-tokenizer with individual digits does |
| [`encode`](#encode) | append the token ids of text |
| [`decode`](#decode) | append the bytes that token ids spell |
| [`init_bytes`](#init_bytes) | initialize a lossless vocabulary with one token per byte and no merges |
| [`train_bpe`](#train_bpe) | train byte-pair merges on the same word boundaries used during encoding |
| [`save`](#save) | write the byte alphabet and ranked merges in GPT-2 format |

---

## Types

### Tokenizer

```mach
pub rec Tokenizer {
    alloc:    std.allocator.Allocator;
    pool:     *u8;
    capacity: usize;
    spans:    *Span;
    count:    usize;
    index:    std.collections.map.MapBy[Piece, usize];
    merges:   std.collections.map.Map[Pair, Merge];
    base:     [BYTES]usize;
    specials: Vector[usize];
    apart:    u1;
    word:     Vector[Symbol];
    queue:    std.collections.heap.Heap[Entry, std.collections.heap.Min];
    touched:  Vector[usize];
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
| `index` | `std.collections.map.MapBy[Piece, usize]` | token id by its bytes |
| `merges` | `std.collections.map.Map[Pair, Merge]` | rank and result of every mergeable pair |
| `base` | `[BYTES]usize` | token id of each single byte, ABSENT for a byte the vocabulary has no token for |
| `specials` | `Vector[usize]` | ids matched whole in text before pre-tokenization |
| `apart` | `u1` | whether every number character is a pre-token of its own |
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
| **returns** | one on success, zero when the vocabulary lacks the token or allocation fails |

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

