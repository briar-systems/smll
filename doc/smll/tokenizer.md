[smll](README.md) / **tokenizer**

# smll.tokenizer

tokenizer for GPT-2 vocab.json/merges.txt and GGUF (gpt2 byte-BPE and llama SentencePiece)

Source: [`src/tokenizer.mach`](../../src/tokenizer.mach)

Uses types from [`smll.gguf`](gguf.md).

| Type | | |
| :--- | :--- | :--- |
| [`Tokenizer`](#tokenizer) | `rec` | a loaded vocabulary, its ranked merges or scores and the scratch state of one encode call |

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
| [`load_gguf`](#load_gguf) | load a tokenizer from an open GGUF v3 file (gpt2 byte-BPE or llama SentencePiece) |

---

## Types

### Tokenizer

```mach
pub rec Tokenizer {
    alloc:            std.allocator.Allocator;
    pool:             *u8;
    capacity:         usize;
    spans:            *Span;
    count:            usize;
    index_key:        std.crypto.hash.siphash.Key;
    index:            std.collections.map.MapKeyed[u64, usize];
    index_next:       *usize;
    merges:           std.collections.map.MapKeyed[Pair, Merge];
    base:             [BYTES]usize;
    specials:         Vector[usize];
    special_trie:     std.collections.map.MapKeyed[u64, usize];
    special_term:     Vector[usize];
    mode:             u8;
    pre:              u8;
    ignore_merges:    u1;
    add_space_prefix: u1;
    add_bos:          u1;
    add_eos:          u1;
    bos:              opt[usize];
    eos:              opt[usize];
    unk:              opt[usize];
    scores:           *f32;
    types:            *u8;
    special_first:    [4]u64;
    word:             Vector[Symbol];
    queue:            std.collections.heap.Heap[Entry, std.collections.heap.Min];
    touched:          Vector[usize];
    spm_text:         Vector[u8];
    spm_syms:         Vector[SpmSym];
    spm_queue:        std.collections.heap.HeapBy[SpmEntry];
}
```

a loaded vocabulary, its ranked merges or scores and the scratch state of one encode call. keep its address stable

| Field | Type | |
| :--- | :--- | :--- |
| `alloc` | `std.allocator.Allocator` | page allocator behind every table |
| `pool` | `*u8` | bytes of every token back to back |
| `capacity` | `usize` | allocated size of pool |
| `spans` | `*Span` | location of each token in pool, by id |
| `count` | `usize` | number of tokens |
| `index_key` | `std.crypto.hash.siphash.Key` | random SipHash-2-4 key for index, merges and special_trie |
| `index` | `std.collections.map.MapKeyed[u64, usize]` | token id head by SipHash-2-4 digest of its bytes |
| `index_next` | `*usize` | collision chain linking token ids sharing a digest (ABSENT terminates) |
| `merges` | `std.collections.map.MapKeyed[Pair, Merge]` | rank and result of every mergeable pair |
| `base` | `[BYTES]usize` | token id of each single byte, ABSENT for a byte the vocabulary has no token for |
| `specials` | `Vector[usize]` | ids matched whole in text before pre-tokenization |
| `special_trie` | `std.collections.map.MapKeyed[u64, usize]` | trie transitions packing (node \<\< 8 \| byte) -> child node |
| `special_term` | `Vector[usize]` | terminal token id for each trie node (ABSENT when non-terminal) |
| `mode` | `u8` | MODE_BPE or MODE_SPM |
| `pre` | `u8` | BPE pre-tokenizer rule (PRE_GPT2, PRE_SMOLLM, PRE_LLAMA3 or PRE_QWEN2) |
| `ignore_merges` | `u1` | whether BPE checks for a whole-piece TOK_NORMAL before merging |
| `add_space_prefix` | `u1` | whether SentencePiece prepends and strips a leading space |
| `add_bos` | `u1` | GGUF add_bos_token metadata flag (not injected automatically by encode) |
| `add_eos` | `u1` | GGUF add_eos_token metadata flag (not injected automatically by encode) |
| `bos` | `opt[usize]` | GGUF bos_token_id metadata, when present |
| `eos` | `opt[usize]` | GGUF eos_token_id metadata, when present |
| `unk` | `opt[usize]` | GGUF unknown_token_id metadata, when present |
| `scores` | `*f32` | per-token SentencePiece scores (nil in MODE_BPE) |
| `types` | `*u8` | per-token GGUF token_type values (nil in legacy APIs) |
| `special_first` | `[4]u64` | 256-bit bitmap of first bytes of specials |
| `word` | `Vector[Symbol]` | symbols of the word being merged |
| `queue` | `std.collections.heap.Heap[Entry, std.collections.heap.Min]` | pending merges of that word |
| `touched` | `Vector[usize]` | symbols whose pair changed in the current round |
| `spm_text` | `Vector[u8]` | escaped SentencePiece scratch text |
| `spm_syms` | `Vector[SpmSym]` | SentencePiece symbols of the current stretch |
| `spm_queue` | `std.collections.heap.HeapBy[SpmEntry]` | pending SentencePiece bigram merges |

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
| **returns** | one on success, zero when the vocabulary lacks the token, the token is empty or allocation fails |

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

append the bytes that token ids spell. a split character leaves bytes that are not valid UTF-8 on their own;
for SentencePiece tokenizers, U+2581 maps to space and a leading space is stripped when add_space_prefix is set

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

each file is replaced atomically. special tokens and digit splitting are runtime options. returns zero for
SentencePiece tokenizers

| Parameter | |
| :--- | :--- |
| `tok` | trained or loaded vocabulary |
| `vocab` | vocabulary JSON destination |
| `merges` | merge list destination |
| **returns** | one when both files were saved |

### load_gguf

```mach
pub fun load_gguf(tok: *Tokenizer, f: *smll.gguf.File) err[smll.gguf.Error]
```

load a tokenizer from an open GGUF v3 file (gpt2 byte-BPE or llama SentencePiece)

records bos, eos, unk, add_bos and add_eos metadata without injecting BOS/EOS implicitly during encode.
rejects unsupported pre-tokenizers, normalization flags, malformed byte tokens and nonfinite scores

| Parameter | |
| :--- | :--- |
| `tok` | destination, reset on entry and released with dnit on success |
| `f` | open GGUF file holding tokenizer.ggml.* metadata |
| **returns** | ok on success, or the gguf.Error explaining the refusal with nothing held |

