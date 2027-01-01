[smll](../README.md) / [format](README.md) / **io**

# smll.format.io

versioned little-endian model weights and training checkpoints. load into a model with identical registration order and shapes

Source: [`src/format/io.mach`](../../../src/format/io.mach)

Uses types from [`smll.optim`](../optim.md), [`smll.tensor`](../tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`RestoreOptions`](#restoreoptions) | `rec` | options for name-matched subset checkpoint restore |
| [`RestoreStats`](#restorestats) | `rec` | summary counts reported by restore_matching |
| [`Bytes`](#bytes) | `rec` | borrowed byte span for serialized weights |

| Functions | |
| :--- | :--- |
| [`read_file`](#read_file) | read one regular file, checking its size before allocating on the tape |
| [`encode`](#encode) | serialize weights and buffers in registration order |
| [`decode`](#decode) | validate the full layout before restoring weights and clearing gradients |
| [`save`](#save) | atomically replace a weight file with the current model |
| [`load`](#load) | restore weights from disk before creating a fresh optimizer |
| [`checkpoint`](#checkpoint) | capture a training boundary after stepping and before accumulating new gradients |
| [`restore`](#restore) | restore parameters, learning rate, step counts, optimizer state and model random state together |
| [`restore_matching`](#restore_matching) | restore a v3 or v4 checkpoint by parameter name, keeping unmatched live parameters at their initialized values |
| [`save_checkpoint`](#save_checkpoint) | atomically save a training checkpoint between optimizer steps |
| [`load_checkpoint`](#load_checkpoint) | restore a checkpoint before starting the next batch |

---

## Types

### RestoreOptions

```mach
pub rec RestoreOptions {
    drop_unexpected: u1;
}
```

options for name-matched subset checkpoint restore

| Field | Type | |
| :--- | :--- | :--- |
| `drop_unexpected` | `u1` | ignore and discard saved parameters absent from the live model instead of failing |

### RestoreStats

```mach
pub rec RestoreStats {
    matched:  usize;
    kept_new: usize;
    dropped:  usize;
}
```

summary counts reported by restore_matching

| Field | Type | |
| :--- | :--- | :--- |
| `matched` | `usize` | parameters and buffers matched by name and restored from the checkpoint |
| `kept_new` | `usize` | live parameters and buffers absent from the checkpoint and kept at their live values |
| `dropped` | `usize` | saved parameters and buffers absent from the live model and discarded |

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

### read_file

```mach
pub fun read_file(t: *smll.tensor.Tape, path: Path, limit: usize) Bytes
```

read one regular file, checking its size before allocating on the tape

| Parameter | |
| :--- | :--- |
| `t` | scratch tape owning the result |
| `path` | source file |
| `limit` | largest permitted file in bytes |
| **returns** | contents, nil data on failure |

### encode

```mach
pub fun encode(t: *smll.tensor.Tape, m: *Model) Bytes
```

serialize weights and buffers in registration order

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

### checkpoint

```mach
pub fun checkpoint(t: *smll.tensor.Tape, o: *smll.optim.Optimizer) Bytes
```

capture a training boundary after stepping and before accumulating new gradients

emits v3 when no parameter has an assigned group and v4 otherwise. the weight section stores unrounded
master values where present, so resume preserves sub-precision updates

| Parameter | |
| :--- | :--- |
| `t` | scratch tape owning the result |
| `o` | optimizer with a fixed parameter registry and no active plan |
| **returns** | checkpoint or an empty span on failure, nil arguments or an active plan |

### restore

```mach
pub fun restore(o: *smll.optim.Optimizer, bytes: Bytes) u1
```

restore parameters, learning rate, step counts, optimizer state and model random state together

| Parameter | |
| :--- | :--- |
| `o` | initialized optimizer with no active plan, matching parameter names, shapes, precisions, training flags, optimizer membership, per-parameter method kinds and registration order |
| `bytes` | immutable checkpoint data separate from the destination |
| **returns** | one on success, zero without changes on nil arguments, an active plan or incompatible state |

### restore_matching

```mach
pub fun restore_matching(o: *smll.optim.Optimizer, bytes: Bytes, options: RestoreOptions, out_stats: *RestoreStats) u1
```

restore a v3 or v4 checkpoint by parameter name, keeping unmatched live parameters at their initialized values

validates the full checkpoint before mutating model or optimizer state. unmatched live parameters keep
their live weights and group settings while their optimizer step counts and slot tensors are reset to zero.
out_stats is zeroed on failure and populated on success when non-nil

| Parameter | |
| :--- | :--- |
| `o` | initialized optimizer with no active plan |
| `bytes` | immutable checkpoint data separate from the destination |
| `options` | matching policy controlling unexpected saved parameters |
| `out_stats` | optional destination receiving matched, kept and dropped parameter counts |
| **returns** | one on success, zero without changes on nil arguments, an active plan or incompatible state |

### save_checkpoint

```mach
pub fun save_checkpoint(o: *smll.optim.Optimizer, path: Path) u1
```

atomically save a training checkpoint between optimizer steps

| Parameter | |
| :--- | :--- |
| `o` | initialized optimizer |
| `path` | destination file |
| **returns** | one on durable success |

### load_checkpoint

```mach
pub fun load_checkpoint(o: *smll.optim.Optimizer, path: Path) u1
```

restore a checkpoint before starting the next batch

| Parameter | |
| :--- | :--- |
| `o` | initialized optimizer with matching model layout and method kinds |
| `path` | checkpoint file |
| **returns** | one on success. file and layout errors leave the destination unchanged. a device failure may interrupt a restore |

