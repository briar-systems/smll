[smll](../README.md) / [models](README.md) / **llama_gguf**

# smll.models.llama_gguf

standalone GGUF v3 loader for Llama-style models using only the public llama and gguf APIs

Source: [`src/models/llama_gguf.mach`](../../../src/models/llama_gguf.mach)

Uses types from [`smll.format.gguf`](../format/gguf.md), [`smll.models.llama`](llama.md), [`smll.nn`](../nn.md).

| Functions | |
| :--- | :--- |
| [`read_gguf`](#read_gguf) | read the dimensions from an opened GGUF v3 file of a Llama, Mistral, Qwen2 or Qwen3 model, rejecting other architectures, sliding-window attention, MoE, and rotary scaling other than linear, YaRN and the factors of Llama 3 |
| [`build_packed_gguf`](#build_packed_gguf) | register a deferred packed Llama matching an opened GGUF v3 file, picking each projection's format from its tensor type via gguf.packed_format and falling back to int8 for int4_min projections when the target device does not support q4_min |
| [`load_gguf`](#load_gguf) | validate and load all Llama weights from an opened GGUF v3 file into a dense model from llama.build or a packed model from llama.build_packed, llama.build_packed_with, or llama_gguf.build_packed_gguf, unpermuting GGUF interleaved rotary rows in attn_q and attn_k |

---

## Functions

### read_gguf

```mach
pub fun read_gguf(f: *smll.format.gguf.File, out: *smll.models.llama.Config) err[smll.format.gguf.Error]
```

read the dimensions from an opened GGUF v3 file of a Llama, Mistral, Qwen2 or Qwen3 model, rejecting other
architectures, sliding-window attention, MoE, and rotary scaling other than linear, YaRN and the factors of Llama 3.
Leaves @out unchanged on failure.

| Parameter | |
| :--- | :--- |
| `f` | opened GGUF v3 file |
| `out` | receives the dimensions |
| **returns** | ok on success, or the gguf.Error reason on failure |

### build_packed_gguf

```mach
pub fun build_packed_gguf(m: *smll.nn.Model, f: *smll.format.gguf.File, out: **smll.models.llama.Llama) err[smll.format.gguf.Error]
```

register a deferred packed Llama matching an opened GGUF v3 file, picking each projection's format from its tensor
type via gguf.packed_format and falling back to int8 for int4_min projections when the target device does not support
q4_min. Validates all expected tensors exist and have loadable types before allocating on m;
fill the result with load_gguf. Leaves @out unchanged on failure and m unchanged on validation failure.

| Parameter | |
| :--- | :--- |
| `m` | initialized empty model placed on the target device and dense precision |
| `f` | opened GGUF v3 file |
| `out` | receives the built model on success |
| **returns** | ok on success, or the gguf.Error reason on failure |

### load_gguf

```mach
pub fun load_gguf(m: *smll.nn.Model, l: *smll.models.llama.Llama, f: *smll.format.gguf.File) err[smll.format.gguf.Error]
```

validate and load all Llama weights from an opened GGUF v3 file into a dense model from llama.build or a packed
model from llama.build_packed, llama.build_packed_with, or llama_gguf.build_packed_gguf, unpermuting GGUF
interleaved rotary rows in attn_q and attn_k. Packed projections are filled directly via gguf.pack_tensor without
dense staging. Always validates finiteness and destination representability before writing; refuses models with
LoRA adapters or extra parameters.
Call before llama.adapt; clears deferred unloaded state via nn.loaded only once the whole load succeeds.
Matches structural dimensions and tied/untied mode (not exact f32/f64 equality on epsilon or theta).
Validation failures leave the model unchanged (or unloaded); read or device failures during transfer can
leave some parameters replaced, so reload before use; the source file must not be modified in place during the call.

| Parameter | |
| :--- | :--- |
| `m` | model owning l, with no extra parameters |
| `l` | dense or packed Llama registered on m |
| `f` | opened GGUF v3 file |
| **returns** | ok on success, or the gguf.Error reason on failure |

