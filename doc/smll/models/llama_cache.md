[smll](../README.md) / [models](README.md) / **llama_cache**

# smll.models.llama_cache

keys and values of past conversations in host memory, for sessions that take turns between several of them

Source: [`src/models/llama_cache.mach`](../../../src/models/llama_cache.mach)

Uses types from [`smll.backend`](../backend.md), [`smll.models.llama`](llama.md), [`smll.models.prefix`](prefix.md).

| Type | | |
| :--- | :--- | :--- |
| [`Store`](#store) | `rec` | blocks of 16 tokens with their keys and values, in a tree where conversations share what they begin with |

| Functions | |
| :--- | :--- |
| [`init`](#init) | start an empty store for sessions like one that is open |
| [`dnit`](#dnit) | release every block and the stage |
| [`lookup`](#lookup) | count the tokens a store could give a session, which counts as no use of them |
| [`restore`](#restore) | bring a session as far into a sequence as the store can, before llama.feed computes the rest |
| [`save`](#save) | keep the whole blocks a session holds, dropping those unused for longest where the limit asks for it |

---

## Types

### Store

```mach
pub rec Store {
    alloc:       *std.allocator.Allocator;
    model:       *smll.models.llama.Llama;
    dtype:       smll.backend.DType;
    products:    smll.backend.DType;
    cache_dtype: smll.backend.DType;
    size:        usize;
    limit:       usize;
    used:        usize;
    blocks:      usize;
    tree:        smll.models.prefix.Tree;
    stage:       *u8;
}
```

blocks of 16 tokens with their keys and values, in a tree where conversations share what they begin with

it belongs to one model and set of precisions and to one thread. when weights of the model change, adapters included, release it and start another

| Field | Type | |
| :--- | :--- | :--- |
| `alloc` | `*std.allocator.Allocator` | allocator of the blocks and the stage |
| `model` | `*smll.models.llama.Llama` | model of the sessions it serves |
| `dtype` | `smll.backend.DType` | compute precision of those sessions |
| `products` | `smll.backend.DType` | effective product precision of those sessions |
| `cache_dtype` | `smll.backend.DType` | key and value cache precision of those sessions |
| `size` | `usize` | bytes of the keys and values of a block |
| `limit` | `usize` | most bytes of all blocks |
| `used` | `usize` | bytes of all blocks |
| `blocks` | `usize` | number of blocks |
| `tree` | `smll.models.prefix.Tree` | the blocks, each with its keys and values after it in memory, as llama.save writes them |
| `stage` | `*u8` | room for the blocks of one transfer, not counted in used |

## Functions

### init

```mach
pub fun init(c: *Store, a: *std.allocator.Allocator, s: *smll.models.llama.Session, limit: usize) u1
```

start an empty store for sessions like one that is open

| Parameter | |
| :--- | :--- |
| `c` | store to initialize |
| `a` | allocator that outlives it |
| `s` | open session, whose model and precisions it takes after setting autocast |
| `limit` | most bytes of blocks, beside room for one transfer |
| **returns** | one on success |

### dnit

```mach
pub fun dnit(c: *Store)
```

release every block and the stage

| Parameter | |
| :--- | :--- |
| `c` | initialized store |

### lookup

```mach
pub fun lookup(c: *Store, ids: *usize, count: usize) usize
```

count the tokens a store could give a session, which counts as no use of them

| Parameter | |
| :--- | :--- |
| `c` | initialized store |
| `ids` | sequence |
| `count` | its tokens |
| **returns** | tokens from the start of the sequence that lie in stored blocks |

### restore

```mach
pub fun restore(c: *Store, s: *smll.models.llama.Session, ids: *usize, count: usize) u1
```

bring a session as far into a sequence as the store can, before llama.feed computes the rest

only blocks past what the session shares with the sequence move, and a session that shares more than is stored stays as it is. a session of another model or precision fails with T.Error.configuration. a failed transfer leaves the session with the blocks before it

| Parameter | |
| :--- | :--- |
| `c` | initialized store |
| `s` | open session |
| `ids` | sequence |
| `count` | its tokens |
| **returns** | one on success, also when nothing was stored, zero with the failure on s.work |

### save

```mach
pub fun save(c: *Store, s: *smll.models.llama.Session) u1
```

keep the whole blocks a session holds, dropping those unused for longest where the limit asks for it

a conversation larger than the limit keeps its beginning. a session of another model or precision fails with T.Error.configuration

| Parameter | |
| :--- | :--- |
| `c` | initialized store |
| `s` | open session |
| **returns** | one on success, zero with the failure on s.work |

