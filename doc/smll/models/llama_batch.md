[smll](../README.md) / [models](README.md) / **llama_batch**

# smll.models.llama_batch

several generations at once, whose keys and values share one pool of blocks on the device

every pass takes the new tokens of all sequences as rows of one matrix, so only the attention knows whose they are and
nothing is padded outside it. a sequence holds a table of blocks, takes them as it grows and shares those of 16 tokens
another one computed

Source: [`src/models/llama_batch.mach`](../../../src/models/llama_batch.mach)

Uses types from [`smll.backend`](../backend.md), [`smll.models.llama`](llama.md), [`smll.models.prefix`](prefix.md), [`smll.nn.cache`](../nn/cache.md), [`smll.tensor`](../tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Decode`](#decode) | `rec` | inputs to one custom paged-KV decode attention call |
| [`DecodeAttention`](#decodeattention) | `rec` | optional custom paged-KV decode attention plugged into a Batch |
| [`Turn`](#turn) | `rec` | the tokens one sequence is to hold after a feed |
| [`Batch`](#batch) | `rec` | the state of several generations |

| Functions | |
| :--- | :--- |
| [`open`](#open) | start with empty sequences on the device the model's parameters live on |
| [`close`](#close) | release the tapes of a batch |
| [`forget`](#forget) | forget a sequence, so its number can stand for another one |
| [`feed`](#feed) | extend sequences together, each reusing the prefix it holds or another one left, and report the scores or top-k selections that follow them |

---

## Types

### Decode

```mach
pub rec Decode {
    queries: *smll.tensor.Tensor;
    keys:    *smll.tensor.Tensor;
    values:  *smll.tensor.Tensor;
    table:   *smll.tensor.Tensor;
    lengths: *smll.tensor.Tensor;
    longest: usize;
    shared:  usize;
}
```

inputs to one custom paged-KV decode attention call

| Field | Type | |
| :--- | :--- | :--- |
| `queries` | `*smll.tensor.Tensor` | queries shaped [1, batch, heads, depth] |
| `keys` | `*smll.tensor.Tensor` | layer key pool shaped [blocks * 16, shared * depth] |
| `values` | `*smll.tensor.Tensor` | layer value pool shaped [blocks * 16, shared * depth] |
| `table` | `*smll.tensor.Tensor` | int32 block indices shaped [batch * ceil(longest / 16)] |
| `lengths` | `*smll.tensor.Tensor` | int32 sequence position counts shaped [batch] |
| `longest` | `usize` | largest position count across the batch |
| `shared` | `usize` | number of shared key and value heads |

### DecodeAttention

```mach
pub rec DecodeAttention {
    context: ptr;
    accepts: fun(ptr, *smll.backend.Device, smll.backend.DType, usize, usize, usize) u1;
    attend:  fun(*smll.tensor.Tape, ptr, *Decode) *smll.tensor.Tensor;
}
```

optional custom paged-KV decode attention plugged into a Batch

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | opaque state passed to accepts and attend |
| `accepts` | `fun(ptr, *smll.backend.Device, smll.backend.DType, usize, usize, usize) u1` | optional predicate checking (context, device, dtype, heads, shared, depth), nil to accept all |
| `attend` | `fun(*smll.tensor.Tape, ptr, *Decode) *smll.tensor.Tensor` | computes [1, batch, heads * depth] for one Decode request. anything a kernel cannot handle belongs in accepts; after that, returning nil must set a failure on the tape with T.fail (otherwise Batch sets T.Error.backend) |

### Turn

```mach
pub rec Turn {
    sequence:   usize;
    ids:        *usize;
    count:      usize;
    scores:     *f64;
    top_k:      usize;
    top_ids:    *usize;
    top_scores: *f64;
}
```

the tokens one sequence is to hold after a feed

| Field | Type | |
| :--- | :--- | :--- |
| `sequence` | `usize` | number of the sequence, below the sequences of the batch |
| `ids` | `*usize` | count token ids below the vocabulary, from the start of the sequence |
| `count` | `usize` | length of the sequence, from 1 to the capacity of the batch |
| `scores` | `*f64` | receives one score per vocabulary entry for the token after the sequence, nil to skip full scores |
| `top_k` | `usize` | number of highest-scoring entries to select, zero to skip selection |
| `top_ids` | `*usize` | receives top_k winning token ids when top_k is positive, must be nil when top_k is zero |
| `top_scores` | `*f64` | optionally receives top_k winning scores when top_k is positive, must be nil when top_k is zero |

### Batch

```mach
pub rec Batch {
    model:     *smll.models.llama.Llama;
    kept:      smll.tensor.Tape;
    work:      smll.tensor.Tape;
    products:  smll.backend.DType;
    pool:      smll.nn.cache.Cache;
    turns:     *smll.tensor.Tensor;
    sequences: *Sequence;
    most:      usize;
    capacity:  usize;
    blocks:    usize;
    used:      usize;
    tree:      smll.models.prefix.Tree;
    nodes:     *Node;
    free:      *usize;
    spare:     usize;
    scores:    *f64;
    decode:    DecodeAttention;
    stage:     FeedStage;
}
```

the state of several generations

| Field | Type | |
| :--- | :--- | :--- |
| `model` | `*smll.models.llama.Llama` | model they run |
| `kept` | `smll.tensor.Tape` | tape owning the pool and the tables, never reset |
| `work` | `smll.tensor.Tape` | tape of one pass, reset before each |
| `products` | `smll.backend.DType` | effective product precision of all blocks in the pool |
| `pool` | `smll.nn.cache.Cache` | rotated keys and values of every block of the model, 16 positions for each block of the pool |
| `turns` | `*smll.tensor.Tensor` | cached rotary cosines and sines on the device |
| `sequences` | `*Sequence` | what each sequence holds |
| `most` | `usize` | number of sequences |
| `capacity` | `usize` | positions one sequence can hold |
| `blocks` | `usize` | blocks of the pool |
| `used` | `usize` | blocks some sequence holds |
| `tree` | `smll.models.prefix.Tree` | whole blocks, also those no sequence holds any more, which stay until the pool needs them |
| `nodes` | `*Node` | memory of the tree, one node for each block of the pool |
| `free` | `*usize` | blocks that hold nothing |
| `spare` | `usize` | number of those |
| `scores` | `*f64` | space callers can use for Turn.scores, one vocabulary-sized row per sequence |
| `decode` | `DecodeAttention` | optional custom paged-KV decode attention hook; when unset or declined, falls back to read + llama.mix |
| `stage` | `FeedStage` | scratch space for selections, grown on demand and retained until close |

## Functions

### open

```mach
pub fun open(b: *Batch, l: *smll.models.llama.Llama, dtype: smll.backend.DType, sequences: usize, capacity: usize, blocks: usize) u1
```

start with empty sequences on the device the model's parameters live on

| Parameter | |
| :--- | :--- |
| `b` | uninitialized batch, whose address must stay stable until close |
| `l` | model that outlives the batch |
| `dtype` | real precision the passes compute and the keys and values are kept in |
| `sequences` | positive number of sequences |
| `capacity` | positive number of positions one sequence can hold |
| `blocks` | positive number of blocks of 16 positions for all sequences together |
| **returns** | one on success, zero with nothing held when memory or the device refuses |

### close

```mach
pub fun close(b: *Batch)
```

release the tapes of a batch

| Parameter | |
| :--- | :--- |
| `b` | batch open succeeded on, or failed on |

### forget

```mach
pub fun forget(b: *Batch, sequence: usize)
```

forget a sequence, so its number can stand for another one

its whole blocks stay for sequences that begin alike, until the pool needs them

| Parameter | |
| :--- | :--- |
| `b` | open batch |
| `sequence` | number of the sequence |

### feed

```mach
pub fun feed(b: *Batch, turns: *Turn, count: usize) u1
```

extend sequences together, each reusing the prefix it holds or another one left, and report the scores or top-k selections that follow them

a turn compares its ids with the tokens its sequence holds and computes only what follows their shared prefix, so an edited, shortened or new sequence needs no special handling. new tokens of all turns share passes of up to 512, in the order of the turns, so a long prompt fed in parts, without scores until the last, holds the others up less. sequences without a turn stay as they are. each turn may request full scores (scores), top-k selection (top_k, top_ids and optional top_scores), or both; matching top_k requests share a device selection when supported and fall back to host sample.topk without modifying b.scores otherwise. changing product precision while the pool holds blocks, even of forgotten sequences, fails with T.Error.configuration

turns that are empty, too long, name a sequence twice, hold an id outside the vocabulary, or pass inconsistent Turn.{top_k, top_ids, top_scores} fields fail with T.Error.bounds and change nothing. top_ids and top_scores are staged across all passes and published only after the entire feed succeeds and settles, so any failure (including invalid device selection indices, backend errors on a later pass, or allocation failure) leaves top_ids and top_scores unchanged, while turn.scores may already have been written for turns that requested full scores (on the same or a later pass). invalid selection indices returned by the device fail with T.Error.backend. when staging allocation or the block pool runs short the feed fails with T.Error.allocation (forgetting a sequence makes room in the pool); that and a failed pass leave every sequence with the prefix it shares with its turn

| Parameter | |
| :--- | :--- |
| `b` | open batch |
| `turns` | count turns of different sequences |
| `count` | positive number of turns |
| **returns** | one on success, zero with the failure on b.work |

