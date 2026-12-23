[smll](../README.md) / [text](README.md) / **wordpiece**

# smll.text.wordpiece

WordPiece tokenizer compatible with BERT, read from a Hugging Face vocab.txt

Source: [`src/text/wordpiece.mach`](../../../src/text/wordpiece.mach)

| Type | | |
| :--- | :--- | :--- |
| [`WordPiece`](#wordpiece) | `rec` | a loaded vocabulary and the scratch state of one encode call |

| Functions | |
| :--- | :--- |
| [`find`](#find) | look a token up by its exact bytes |
| [`parse`](#parse) | build an uncased tokenizer from the bytes of a vocab.txt |
| [`load`](#load) | build an uncased tokenizer from a vocab.txt on disk |
| [`dnit`](#dnit) | release every table |
| [`count`](#count) | number of tokens in the vocabulary |
| [`keep_case`](#keep_case) | keep case and accents, as a cased vocabulary needs |
| [`encode`](#encode) | append the token ids of text, without the tokens that frame a sentence |
| [`sentence`](#sentence) | append one sentence as an encoder takes it: [CLS], the ids of text, [SEP], cut to a limit by dropping the last pieces, as Hugging Face truncates |
| [`decode`](#decode) | append the text that token ids spell: pieces joined, words a blank apart |

---

## Types

### WordPiece

```mach
pub rec WordPiece {
    alloc:    std.allocator.Allocator;
    pool:     *u8;
    capacity: usize;
    spans:    *Span;
    count:    usize;
    index:    std.collections.map.MapBy[Piece, usize];
    unknown:  usize;
    opening:  usize;
    closing:  usize;
    padding:  usize;
    cased:    u1;
    word:     Vector[u8];
    letters:  usize;
}
```

a loaded vocabulary and the scratch state of one encode call. keep its address stable

| Field | Type | |
| :--- | :--- | :--- |
| `alloc` | `std.allocator.Allocator` | page allocator behind every table |
| `pool` | `*u8` | bytes of every token back to back |
| `capacity` | `usize` | allocated size of pool |
| `spans` | `*Span` | location of each token in pool, by id |
| `count` | `usize` | number of tokens |
| `index` | `std.collections.map.MapBy[Piece, usize]` | token id by its bytes |
| `unknown` | `usize` | id of [UNK], which stands for a word the vocabulary cannot spell |
| `opening` | `usize` | id of [CLS], which opens a sentence |
| `closing` | `usize` | id of [SEP], which closes one |
| `padding` | `usize` | id of [PAD], which fills a batch to one length |
| `cased` | `u1` | whether case and accents are kept, zero for an uncased vocabulary |
| `word` | `Vector[u8]` | the word being cut, after MARK bytes of room for the continuation mark |
| `letters` | `usize` | characters in word |

## Functions

### find

```mach
pub fun find(tok: *WordPiece, token: *u8, length: usize, id: *usize) u1
```

look a token up by its exact bytes

| Parameter | |
| :--- | :--- |
| `tok` | loaded tokenizer |
| `token` | token bytes, such as [MASK] or ##ing |
| `length` | number of token bytes |
| `id` | receives the token id |
| **returns** | one when the vocabulary holds the token |

### parse

```mach
pub fun parse(tok: *WordPiece, vocab: *u8, length: usize) u1
```

build an uncased tokenizer from the bytes of a vocab.txt

| Parameter | |
| :--- | :--- |
| `tok` | uninitialized destination |
| `vocab` | one token per line, the line number being its id |
| `length` | number of vocab bytes |
| **returns** | one on success, zero with nothing held when two lines spell one token or [UNK], [CLS], [SEP] or [PAD] is missing |

### load

```mach
pub fun load(tok: *WordPiece, vocab: Path) u1
```

build an uncased tokenizer from a vocab.txt on disk

| Parameter | |
| :--- | :--- |
| `tok` | uninitialized destination |
| `vocab` | path of vocab.txt |
| **returns** | one on success, zero with nothing held when the file cannot be read or parse refuses it |

### dnit

```mach
pub fun dnit(tok: *WordPiece)
```

release every table

| Parameter | |
| :--- | :--- |
| `tok` | tokenizer that parse or load built |

### count

```mach
pub fun count(tok: *WordPiece) usize
```

number of tokens in the vocabulary

| Parameter | |
| :--- | :--- |
| `tok` | loaded tokenizer |
| **returns** | one more than the largest id |

### keep_case

```mach
pub fun keep_case(tok: *WordPiece)
```

keep case and accents, as a cased vocabulary needs. a tokenizer starts uncased, lowercasing and dropping accents
as Hugging Face does for do_lower_case

| Parameter | |
| :--- | :--- |
| `tok` | loaded tokenizer |

### encode

```mach
pub fun encode(tok: *WordPiece, text: *u8, length: usize, out: *Vector[usize]) u1
```

append the token ids of text, without the tokens that frame a sentence. one tokenizer serves one call at a time

| Parameter | |
| :--- | :--- |
| `tok` | loaded tokenizer |
| `text` | UTF-8 bytes to encode |
| `length` | number of text bytes |
| `out` | caller-owned vector that receives the ids |
| **returns** | one on success, zero with out unchanged on allocation failure |

### sentence

```mach
pub fun sentence(tok: *WordPiece, text: *u8, length: usize, limit: usize, out: *Vector[usize]) u1
```

append one sentence as an encoder takes it: [CLS], the ids of text, [SEP], cut to a limit by dropping the last
pieces, as Hugging Face truncates

| Parameter | |
| :--- | :--- |
| `tok` | loaded tokenizer |
| `text` | UTF-8 bytes to encode |
| `length` | number of text bytes |
| `limit` | the most ids to append, at least two, normally the positions the model has |
| `out` | caller-owned vector that receives the ids |
| **returns** | one on success, zero with out unchanged when the limit is below two or allocation fails |

### decode

```mach
pub fun decode(tok: *WordPiece, ids: *usize, count: usize, out: *Vector[u8]) u1
```

append the text that token ids spell: pieces joined, words a blank apart

| Parameter | |
| :--- | :--- |
| `tok` | loaded tokenizer |
| `ids` | token ids to decode |
| `count` | number of ids |
| `out` | caller-owned vector that receives the bytes |
| **returns** | one on success, zero with out unchanged for an id outside the vocabulary or on allocation failure |

