[smll](../README.md) / [models](README.md) / **llama**

# smll.models.llama

Llama-style decoder language models: pre-normalized blocks of rotary attention with grouped key and value heads
and a gated perceptron, under the parameter names Hugging Face publishes, so safetensors.load fills them

Source: [`src/models/llama.mach`](../../../src/models/llama.mach)

Uses types from [`smll.backend`](../backend.md), [`smll.nn`](../nn.md), [`smll.tensor`](../tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Config`](#config) | `rec` | dimensions of a model, as a Hugging Face config.json states them |
| [`Block`](#block) | `rec` | one transformer block |
| [`Llama`](#llama) | `rec` | a model registered on an nn.Model, which owns it |
| [`Session`](#session) | `rec` | the state of one generation: the keys and values of every position fed so far, so each new token costs one position |

| Functions | |
| :--- | :--- |
| [`valid`](#valid) | whether dimensions describe a model this module can build |
| [`read`](#read) | read the dimensions from a Hugging Face config.json |
| [`build`](#build) | register a model under the parameter names of a Hugging Face Llama checkpoint: model.embed_tokens.weight, model.layers.\<n>.self_attn.q_proj.weight and so on, with the output projection tied to the embeddings |
| [`logits`](#logits) | scores of the next token after every position of whole sequences, for training and evaluation |
| [`open`](#open) | start a generation on the device the model's parameters live on |
| [`close`](#close) | release a session's tapes |
| [`restart`](#restart) | forget every position, so the next feed starts a new sequence |
| [`feed`](#feed) | feed a sequence the session has seen a prefix of and report the scores of the token that follows it |

---

## Types

### Config

```mach
pub rec Config {
    vocabulary: usize;
    width:      usize;
    layers:     usize;
    heads:      usize;
    shared:     usize;
    hidden:     usize;
    epsilon:    f64;
    theta:      f64;
}
```

dimensions of a model, as a Hugging Face config.json states them

| Field | Type | |
| :--- | :--- | :--- |
| `vocabulary` | `usize` | tokens, vocab_size |
| `width` | `usize` | features per position, hidden_size |
| `layers` | `usize` | transformer blocks, num_hidden_layers |
| `heads` | `usize` | query heads dividing the width into even depths, num_attention_heads |
| `shared` | `usize` | key and value heads, each serving heads / shared query heads, num_key_value_heads |
| `hidden` | `usize` | width of the gated perceptron, intermediate_size |
| `epsilon` | `f64` | positive stabilizer of every normalization, rms_norm_eps |
| `theta` | `f64` | base of the rotary frequencies, above one, rope_theta |

### Block

```mach
pub rec Block {
    input_norm: *smll.nn.RmsNorm;
    q:          *smll.nn.Parameter;
    k:          *smll.nn.Parameter;
    v:          *smll.nn.Parameter;
    o:          *smll.nn.Parameter;
    post_norm:  *smll.nn.RmsNorm;
    gate:       *smll.nn.Parameter;
    up:         *smll.nn.Parameter;
    down:       *smll.nn.Parameter;
}
```

one transformer block

| Field | Type | |
| :--- | :--- | :--- |
| `input_norm` | `*smll.nn.RmsNorm` | normalization before attention |
| `q` | `*smll.nn.Parameter` | query projection, [width, width] |
| `k` | `*smll.nn.Parameter` | key projection, [shared * depth, width] |
| `v` | `*smll.nn.Parameter` | value projection, [shared * depth, width] |
| `o` | `*smll.nn.Parameter` | attention output projection, [width, width] |
| `post_norm` | `*smll.nn.RmsNorm` | normalization before the perceptron |
| `gate` | `*smll.nn.Parameter` | projection whose SiLU gates the perceptron, [hidden, width] |
| `up` | `*smll.nn.Parameter` | projection the gate multiplies, [hidden, width] |
| `down` | `*smll.nn.Parameter` | projection back to the width, [width, hidden] |

### Llama

```mach
pub rec Llama {
    config: Config;
    embed:  *smll.nn.Embedding;
    blocks: *Block;
    norm:   *smll.nn.RmsNorm;
    rates:  *f64;
    frugal: u1;
}
```

a model registered on an nn.Model, which owns it

| Field | Type | |
| :--- | :--- | :--- |
| `config` | `Config` | dimensions |
| `embed` | `*smll.nn.Embedding` | token embeddings, reused as the output projection |
| `blocks` | `*Block` | config.layers transformer blocks |
| `norm` | `*smll.nn.RmsNorm` | final normalization |
| `rates` | `*f64` | angle each pair of features turns per position, depth / 2 values |
| `frugal` | `u1` | set to recompute each block during backward instead of keeping its intermediates, trading time for memory |

### Session

```mach
pub rec Session {
    model:    *Llama;
    kept:     smll.tensor.Tape;
    work:     smll.tensor.Tape;
    keys:     **smll.tensor.Tensor;
    values:   **smll.tensor.Tensor;
    capacity: usize;
    seen:     usize;
}
```

the state of one generation: the keys and values of every position fed so far, so each new token costs one position

| Field | Type | |
| :--- | :--- | :--- |
| `model` | `*Llama` | model the session runs |
| `kept` | `smll.tensor.Tape` | tape owning the keys and values, never reset |
| `work` | `smll.tensor.Tape` | tape of one pass, reset before each |
| `keys` | `**smll.tensor.Tensor` | rotated keys per block, one row per position |
| `values` | `**smll.tensor.Tensor` | values per block, one row per position |
| `capacity` | `usize` | positions the session can hold |
| `seen` | `usize` | positions fed so far |

## Functions

### valid

```mach
pub fun valid(c: Config) u1
```

whether dimensions describe a model this module can build

| Parameter | |
| :--- | :--- |
| `c` | dimensions |
| **returns** | one when every count is positive, the heads divide evenly into even depths and the constants are in range |

### read

```mach
pub fun read(a: *std.allocator.Allocator, path: Path, out: *Config) u1
```

read the dimensions from a Hugging Face config.json

| Parameter | |
| :--- | :--- |
| `a` | allocator for the file and its parse, released before returning |
| `path` | config.json of a Llama-style model |
| `out` | receives the dimensions |
| **returns** | one on success, zero when the file is unreadable, lacks a field or states dimensions valid refuses |

### build

```mach
pub fun build(m: *smll.nn.Model, c: Config) *Llama
```

register a model under the parameter names of a Hugging Face Llama checkpoint: model.embed_tokens.weight,
model.layers.\<n>.self_attn.q_proj.weight and so on, with the output projection tied to the embeddings.
safetensors.load then fills it from a published model.safetensors

| Parameter | |
| :--- | :--- |
| `m` | initialized model, placed where the parameters should live |
| `c` | dimensions valid accepts |
| **returns** | model owned by m, or nil with a configuration error on m's memory tape when the dimensions are refused |

### logits

```mach
pub fun logits(t: *smll.tensor.Tape, l: *Llama, tokens: *smll.tensor.Tensor, batch: usize) *smll.tensor.Tensor
```

scores of the next token after every position of whole sequences, for training and evaluation

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result. on a training tape the result carries gradients to every parameter |
| `l` | model |
| `tokens` | int32 vector of batch equal-length sequences back to back, from T.indices |
| `batch` | positive number of sequences |
| **returns** | scores shaped [batch, positions, vocabulary], position p of a sequence seeing only tokens up to p, or nil on failure |

### open

```mach
pub fun open(s: *Session, l: *Llama, dtype: smll.backend.DType, capacity: usize) u1
```

start a generation on the device the model's parameters live on

| Parameter | |
| :--- | :--- |
| `s` | uninitialized session, whose address must stay stable until close |
| `l` | model that outlives the session |
| `dtype` | real precision the passes compute and the keys and values are kept in |
| `capacity` | positive number of positions the session can hold |
| **returns** | one on success, zero with nothing held when memory or the device refuses |

### close

```mach
pub fun close(s: *Session)
```

release a session's tapes

| Parameter | |
| :--- | :--- |
| `s` | session open succeeded on, or failed on |

### restart

```mach
pub fun restart(s: *Session)
```

forget every position, so the next feed starts a new sequence

| Parameter | |
| :--- | :--- |
| `s` | open session |

### feed

```mach
pub fun feed(s: *Session, ids: *usize, count: usize, scores: *f64) u1
```

feed a sequence the session has seen a prefix of and report the scores of the token that follows it

only the tokens past the prefix are computed: a new sequence in one causal pass, and tokens after it one position
at a time. the tokens before s.seen must be the ones fed earlier

| Parameter | |
| :--- | :--- |
| `s` | open session |
| `ids` | count token ids below the vocabulary |
| `count` | length of the sequence, above s.seen and at most s.capacity |
| `scores` | receives one score per vocabulary entry for the token after the sequence |
| **returns** | one on success, zero with the failure on s.work |

