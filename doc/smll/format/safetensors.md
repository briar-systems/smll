[smll](../README.md) / [format](README.md) / **safetensors**

# smll.format.safetensors

model parameters in the safetensors format, keyed by parameter name. every tensor keeps its storage precision on save and converts to the parameter's on load

Source: [`src/format/safetensors.mach`](../../../src/format/safetensors.mach)

Uses types from [`smll.tensor`](../tensor.md).

| Functions | |
| :--- | :--- |
| [`encode`](#encode) | serialize every parameter and buffer under its name |
| [`decode`](#decode) | restore every parameter by name after checking its layout, ignoring tensors the model lacks |
| [`decode_checked`](#decode_checked) | validate the archive and optionally reject nonfinite or overflowing values before loading |
| [`save`](#save) | atomically write every parameter to a safetensors file |
| [`load`](#load) | restore parameters by name from a safetensors file without holding the full archive in host memory |
| [`load_checked`](#load_checked) | stream a bounded regular safetensors file, validating its layout and optional numerical constraints before transfer |
| [`load_sharded`](#load_sharded) | restore parameters from a sharded safetensors directory referenced by a Hugging Face index JSON |
| [`load_sharded_checked`](#load_sharded_checked) | stream a confined sharded safetensors checkpoint with per-file size limits and optional strict checking |

---

## Functions

### encode

```mach
pub fun encode(t: *smll.tensor.Tape, m: *Model) Bytes
```

serialize every parameter and buffer under its name

| Parameter | |
| :--- | :--- |
| `t` | scratch tape owning the returned bytes |
| `m` | model with no parameter named __metadata__ |
| **returns** | safetensors bytes or an empty span on failure |

### decode

```mach
pub fun decode(m: *Model, bytes: Bytes) u1
```

restore every parameter by name after checking its layout, ignoring tensors the model lacks

| Parameter | |
| :--- | :--- |
| `m` | model with no parameter named __metadata__ |
| `bytes` | safetensors data readable for the duration of this call |
| **returns** | one on success, zero with the model unchanged when a parameter is missing or mismatched |

### decode_checked

```mach
pub fun decode_checked(m: *Model, bytes: Bytes, strict: u1) u1
```

validate the archive and optionally reject nonfinite or overflowing values before loading

| Parameter | |
| :--- | :--- |
| `m` | destination model |
| `bytes` | complete safetensors archive |
| `strict` | require finite values in both file and destination precision |
| **returns** | one on success. validation failures leave the model unchanged. a device failure during transfer can leave some parameters replaced, so load the model again before use |

### save

```mach
pub fun save(m: *Model, path: Path) u1
```

atomically write every parameter to a safetensors file

| Parameter | |
| :--- | :--- |
| `m` | model with no parameter named __metadata__ |
| `path` | destination file |
| **returns** | one on durable success |

### load

```mach
pub fun load(m: *Model, path: Path) u1
```

restore parameters by name from a safetensors file without holding the full archive in host memory

| Parameter | |
| :--- | :--- |
| `m` | model with the expected parameter names and shapes |
| `path` | source regular file; must not be modified in place during the call |
| **returns** | one on success. validation failures leave the model unchanged. a read or device failure during transfer can leave some parameters replaced, so load the model again before use |

### load_checked

```mach
pub fun load_checked(m: *Model, path: Path, limit: usize, strict: u1) u1
```

stream a bounded regular safetensors file, validating its layout and optional numerical constraints before transfer

| Parameter | |
| :--- | :--- |
| `m` | destination model |
| `path` | safetensors regular file; must not be modified in place during the call |
| `limit` | maximum file size in bytes up to 64 GiB |
| `strict` | require finite values before and after conversion (integer destinations are always checked) |
| **returns** | one on success. validation failures leave the model unchanged. a read or device failure during transfer can leave some parameters replaced, so load the model again before use |

### load_sharded

```mach
pub fun load_sharded(m: *Model, index_path: Path) u1
```

restore parameters from a sharded safetensors directory referenced by a Hugging Face index JSON

| Parameter | |
| :--- | :--- |
| `m` | model with the expected parameter names and shapes |
| `index_path` | path to model.safetensors.index.json; symlinks are refused for the index file and every shard (and the parent directory itself on POSIX), and files must not be modified in place during the call |
| **returns** | one on success. validation and confinement failures leave the model unchanged. a read or device failure during transfer can leave some parameters replaced, so load the model again before use |

### load_sharded_checked

```mach
pub fun load_sharded_checked(m: *Model, index_path: Path, limit: usize, strict: u1) u1
```

stream a confined sharded safetensors checkpoint with per-file size limits and optional strict checking

limit applies per file: the index JSON is capped at min(limit, HEADER_MAX) and each opened shard must be
a regular file of at most limit bytes. at most one file handle under the pinned parent directory is kept
open at a time, symlinks are refused for the index file and every shard (and the parent directory itself
on POSIX), retained non-metadata tensor names across all shards are capped at 100 MB (SEEN_BYTES_MAX),
and pass 2 verifies each shard's recorded identity and size before transferring parameter bytes

| Parameter | |
| :--- | :--- |
| `m` | destination model |
| `index_path` | path to safetensors index JSON in the same directory as its shards; files must not be modified in place during the call |
| `limit` | maximum size in bytes per file (index capped at min(limit, HEADER_MAX)), up to 64 GiB |
| `strict` | require finite values before and after conversion (integer destinations are always checked) |
| **returns** | one on success. validation and confinement failures leave the model unchanged. a read or device failure during transfer can leave some parameters replaced, so load the model again before use |

