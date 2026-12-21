[smll](README.md) / **safetensors**

# smll.safetensors

model parameters in the safetensors format, keyed by parameter name. every tensor keeps its storage precision on save and converts to the parameter's on load

Source: [`src/safetensors.mach`](../../src/safetensors.mach)

Uses types from [`smll.tensor`](tensor.md).

| Functions | |
| :--- | :--- |
| [`encode`](#encode) | serialize every parameter and buffer under its name |
| [`decode`](#decode) | restore every parameter by name after checking its layout, ignoring tensors the model lacks |
| [`save`](#save) | atomically write every parameter to a safetensors file |
| [`load`](#load) | restore parameters by name from a safetensors file |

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

restore parameters by name from a safetensors file

| Parameter | |
| :--- | :--- |
| `m` | model with the expected parameter names and shapes |
| `path` | source file |
| **returns** | one on success. file and layout errors leave the model unchanged. a device failure may interrupt a restore |

