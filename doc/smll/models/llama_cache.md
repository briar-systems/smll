[smll](../README.md) / [models](README.md) / **llama_cache**

# smll.models.llama_cache

host-memory prefix-tree KV cache for llama.Session

Source: [`src/models/llama_cache.mach`](../../../src/models/llama_cache.mach)

Uses types from [`smll.backend`](../backend.md), [`smll.models.llama`](llama.md).

| Type | | |
| :--- | :--- | :--- |
| [`Store`](#store) | `rec` | host-memory prefix tree of 16-token KV blocks belonging to one model and precision |

| Functions | |
| :--- | :--- |
| [`init`](#init) | initialize a prefix-tree KV cache bound to the model and precision of an open session |
| [`dnit`](#dnit) | release every stored node and the staging buffer, leaving the store empty |
| [`lookup`](#lookup) | count the tokens at the start of a sequence held in whole cached blocks |
| [`restore`](#restore) | load cached blocks matching the start of a sequence past what the session already shares |
| [`save`](#save) | store the whole 16-token blocks held by a session that the cache lacks |

---

## Types

### Store

```mach
pub rec Store {
    alloc:  *std.allocator.Allocator;
    model:  *smll.models.llama.Llama;
    dtype:  smll.backend.DType;
    row:    usize;
    limit:  usize;
    used:   usize;
    blocks: usize;
    root:   *Node;
    oldest: *Node;
    newest: *Node;
    stage:  *u8;
}
```

host-memory prefix tree of 16-token KV blocks belonging to one model and precision

empty the store whenever the model's weights change, adapters included. a store is not safe to use from several threads at once

| Field | Type | |
| :--- | :--- | :--- |
| `alloc` | `*std.allocator.Allocator` | allocator owning every node and the staging buffer |
| `model` | `*smll.models.llama.Llama` | model the stored rows belong to |
| `dtype` | `smll.backend.DType` | precision of the stored rows |
| `row` | `usize` | bytes of one position in one layer's keys or values |
| `limit` | `usize` | maximum bytes of stored nodes, apart from the fixed staging buffer |
| `used` | `usize` | bytes currently held by stored nodes |
| `blocks` | `usize` | number of stored blocks |
| `root` | `*Node` | first top-level block of the prefix tree |
| `oldest` | `*Node` | least recently used block, always a leaf |
| `newest` | `*Node` | most recently used block |
| `stage` | `*u8` | fixed host buffer for transferring up to 8 blocks at once |

## Functions

### init

```mach
pub fun init(c: *Store, a: *std.allocator.Allocator, s: *smll.models.llama.Session, limit: usize) u1
```

initialize a prefix-tree KV cache bound to the model and precision of an open session

reserves a fixed host staging buffer for transfers apart from the node byte limit

| Parameter | |
| :--- | :--- |
| `c` | uninitialized store |
| `a` | allocator for stored nodes and the staging buffer |
| `s` | open session defining the model and precision |
| `limit` | maximum bytes of stored nodes |
| **returns** | one on success, zero leaving c empty |

### dnit

```mach
pub fun dnit(c: *Store)
```

release every stored node and the staging buffer, leaving the store empty

| Parameter | |
| :--- | :--- |
| `c` | store to empty, or nil |

### lookup

```mach
pub fun lookup(c: *Store, ids: *usize, count: usize) usize
```

count the tokens at the start of a sequence held in whole cached blocks

does not change eviction order

| Parameter | |
| :--- | :--- |
| `c` | initialized store |
| `ids` | token ids to match |
| `count` | number of token ids at ids |
| **returns** | multiple of 16 tokens matching from position zero |

### restore

```mach
pub fun restore(c: *Store, s: *smll.models.llama.Session, ids: *usize, count: usize) u1
```

load cached blocks matching the start of a sequence past what the session already shares

marks matched blocks as recently used. a mismatch in model or precision fails with T.Error.configuration, a nil id pointer for nonzero count fails with T.Error.bounds

| Parameter | |
| :--- | :--- |
| `c` | initialized store |
| `s` | open session for the same model and precision |
| `ids` | token ids to restore |
| `count` | number of token ids at ids |
| **returns** | one on success, zero with the failure on s.work |

### save

```mach
pub fun save(c: *Store, s: *smll.models.llama.Session) u1
```

store the whole 16-token blocks held by a session that the cache lacks

evicts least recently used leaves as needed to stay within the byte limit. a mismatch in model or precision fails with T.Error.configuration

| Parameter | |
| :--- | :--- |
| `c` | initialized store |
| `s` | open session for the same model and precision |
| **returns** | one on success, zero with the failure on s.work |

