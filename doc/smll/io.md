[smll](README.md) / **io**

# smll.io

versioned little-endian model weights. load into a model with identical registration order and shapes

Source: [`src/io.mach`](../../src/io.mach)

Uses types from [`smll.tensor`](tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Bytes`](#bytes) | `rec` | borrowed byte span for serialized weights |

| Functions | |
| :--- | :--- |
| [`encode`](#encode) | serialize weights in registration order |
| [`decode`](#decode) | validate the full layout before restoring weights and clearing gradients |
| [`save`](#save) | atomically replace a weight file with the current model |
| [`load`](#load) | restore weights from disk before creating a fresh optimizer |

---

## Types

### Bytes

```mach
pub rec Bytes {
    data:   *u8;
    length: usize;
}
```

borrowed byte span for serialized weights

| Field | Type | |
| :--- | :--- | :--- |
| `data` | `*u8` | first byte |
| `length` | `usize` | number of readable bytes |

## Functions

### encode

```mach
pub fun encode(t: *smll.tensor.Tape, m: *Model) Bytes
```

serialize weights in registration order

| Parameter | |
| :--- | :--- |
| `t` | scratch tape owning the returned bytes |
| `m` | initialized model |
| **returns** | byte span or an empty span on failure |

### decode

```mach
pub fun decode(m: *Model, bytes: Bytes) u1
```

validate the full layout before restoring weights and clearing gradients

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `bytes` | serialized weights readable for the duration of this call |
| **returns** | one on success, zero with the model unchanged on invalid layout |

### save

```mach
pub fun save(m: *Model, path: Path) u1
```

atomically replace a weight file with the current model

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `path` | filesystem path |
| **returns** | one on durable success, zero on allocation or filesystem failure |

### load

```mach
pub fun load(m: *Model, path: Path) u1
```

restore weights from disk before creating a fresh optimizer

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `path` | filesystem path |
| **returns** | one on success, zero on read or layout failure |

