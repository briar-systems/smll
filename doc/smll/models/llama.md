[smll](../README.md) / [models](README.md) / **llama**

# smll.models.llama

Llama-style decoder language models: pre-normalized blocks of rotary attention with grouped key and value heads
and a gated perceptron, under the parameter names Hugging Face publishes, so safetensors.load fills them

Source: [`src/models/llama.mach`](../../../src/models/llama.mach)

Uses types from [`smll.backend`](../backend.md), [`smll.nn`](../nn.md), [`smll.quant`](../quant.md), [`smll.tensor`](../tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Config`](#config) | `rec` | dimensions of a model, as a Hugging Face config.json states them |
| [`Projection`](#projection) | `rec` | one bias-free projection of a block |
| [`Block`](#block) | `rec` | one transformer block |
| [`Targets`](#targets) | `rec` | the projections of every block that adapters are trained on |
| [`Formats`](#formats) | `rec` | packed format of each projection of one transformer block |
| [`Llama`](#llama) | `rec` | a model registered on an nn.Model, which owns it |
| [`Session`](#session) | `rec` | the state of one generation: the keys and values of every position fed so far, so each new token costs one position |

| Functions | |
| :--- | :--- |
| [`valid`](#valid) | whether dimensions describe a model this module can build |
| [`read`](#read) | read the dimensions from a Hugging Face config.json |
| [`build`](#build) | register a model under the parameter names of a Hugging Face Llama checkpoint: model.embed_tokens.weight, model.layers.\<n>.self_attn.q_proj.weight and optionally lm_head.weight |
| [`build_packed`](#build_packed) | register a deferred inference model whose block projections are blank packed matrices filled by a loader |
| [`build_packed_with`](#build_packed_with) | register a deferred inference model whose block projections are blank packed matrices whose per-layer formats come from choose(context, layer, ?formats) |
| [`pack`](#pack) | copy a model for inference with every projection of its blocks packed to eight or four bits |
| [`bytes`](#bytes) | device storage of a model's weights, dense and packed, without gradients or sessions |
| [`attention`](#attention) | the query and value projections, the pair adapters are most often trained on |
| [`every`](#every) | every projection of a block |
| [`adapt`](#adapt) | train low-rank adapters on a model in place of its weights |
| [`logits`](#logits) | scores of the next token after every position of whole sequences, for training and evaluation |
| [`open`](#open) | start a generation on the device the model's parameters live on |
| [`close`](#close) | release a session's tapes |
| [`restart`](#restart) | forget every position, so the next feed starts a new sequence |
| [`feed`](#feed) | feed a sequence, reusing any shared prefix held by the session, and report the scores of the token that follows it |
| [`state_bytes`](#state_bytes) | host bytes needed by save and restore for count positions of a session, in its own precision |
| [`save`](#save) | copy the keys, values and token ids of count held positions starting at first into host memory |
| [`restore`](#restore) | copy the keys, values and token ids of count positions from host memory into a session starting at first |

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
    untied:     u1;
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
| `untied` | `u1` | register a separate lm_head.weight instead of sharing the embedding table |
| `theta` | `f64` | base of the rotary frequencies, above one, rope_theta |

### Projection

```mach
pub rec Projection {
    weight:  *smll.nn.Parameter;
    packed:  *smll.quant.Matrix;
    adapter: *smll.nn.Lora;
}
```

one bias-free projection of a block

| Field | Type | |
| :--- | :--- | :--- |
| `weight` | `*smll.nn.Parameter` | matrix shaped [outputs, inputs], nil when packed |
| `packed` | `*smll.quant.Matrix` | the same matrix in packed form, nil when dense |
| `adapter` | `*smll.nn.Lora` | low-rank correction added to either, nil for none |

### Block

```mach
pub rec Block {
    input_norm: *smll.nn.RmsNorm;
    q:          Projection;
    k:          Projection;
    v:          Projection;
    o:          Projection;
    post_norm:  *smll.nn.RmsNorm;
    gate:       Projection;
    up:         Projection;
    down:       Projection;
}
```

one transformer block

| Field | Type | |
| :--- | :--- | :--- |
| `input_norm` | `*smll.nn.RmsNorm` | normalization before attention |
| `q` | `Projection` | query projection, [width, width] |
| `k` | `Projection` | key projection, [shared * depth, width] |
| `v` | `Projection` | value projection, [shared * depth, width] |
| `o` | `Projection` | attention output projection, [width, width] |
| `post_norm` | `*smll.nn.RmsNorm` | normalization before the perceptron |
| `gate` | `Projection` | projection whose SiLU gates the perceptron, [hidden, width] |
| `up` | `Projection` | projection the gate multiplies, [hidden, width] |
| `down` | `Projection` | projection back to the width, [width, hidden] |

### Targets

```mach
pub rec Targets {
    q:    u1;
    k:    u1;
    v:    u1;
    o:    u1;
    gate: u1;
    up:   u1;
    down: u1;
}
```

the projections of every block that adapters are trained on

| Field | Type | |
| :--- | :--- | :--- |
| `q` | `u1` | queries |
| `k` | `u1` | keys |
| `v` | `u1` | values |
| `o` | `u1` | attention output |
| `gate` | `u1` | perceptron gate |
| `up` | `u1` | perceptron values |
| `down` | `u1` | perceptron output |

### Formats

```mach
pub rec Formats {
    q:    smll.quant.Format;
    k:    smll.quant.Format;
    v:    smll.quant.Format;
    o:    smll.quant.Format;
    gate: smll.quant.Format;
    up:   smll.quant.Format;
    down: smll.quant.Format;
}
```

packed format of each projection of one transformer block

| Field | Type | |
| :--- | :--- | :--- |
| `q` | `smll.quant.Format` | queries |
| `k` | `smll.quant.Format` | keys |
| `v` | `smll.quant.Format` | values |
| `o` | `smll.quant.Format` | attention output |
| `gate` | `smll.quant.Format` | perceptron gate |
| `up` | `smll.quant.Format` | perceptron values |
| `down` | `smll.quant.Format` | perceptron output |

### Llama

```mach
pub rec Llama {
    config: Config;
    embed:  *smll.nn.Embedding;
    output: smll.nn.Linear;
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
| `embed` | `*smll.nn.Embedding` | token embeddings |
| `output` | `smll.nn.Linear` | vocabulary projection, sharing the embedding parameter when tied |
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
    cosine:   *smll.tensor.Tensor;
    sine:     *smll.tensor.Tensor;
    ids:      *usize;
    capacity: usize;
    seen:     usize;
}
```

the state of one generation: the keys and values of every position fed so far, so each new token costs one position

| Field | Type | |
| :--- | :--- | :--- |
| `model` | `*Llama` | model the session runs |
| `kept` | `smll.tensor.Tape` | tape owning the keys, values and kept token ids, never reset |
| `work` | `smll.tensor.Tape` | tape of one pass, reset before each |
| `keys` | `**smll.tensor.Tensor` | rotated keys per block, one row per position |
| `values` | `**smll.tensor.Tensor` | values per block, one row per position |
| `cosine` | `*smll.tensor.Tensor` | cached rotary cosines on the session device |
| `sine` | `*smll.tensor.Tensor` | cached rotary sines on the session device |
| `ids` | `*usize` | token ids held at positions 0..seen |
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
| **returns** | one on success, zero on missing dimensions or unsupported activation, bias, head depth or rotary settings |

### build

```mach
pub fun build(m: *smll.nn.Model, c: Config) *Llama
```

register a model under the parameter names of a Hugging Face Llama checkpoint: model.embed_tokens.weight,
model.layers.\<n>.self_attn.q_proj.weight and optionally lm_head.weight.
safetensors.load then fills it from a published model.safetensors

| Parameter | |
| :--- | :--- |
| `m` | initialized model, placed where the parameters should live |
| `c` | dimensions valid accepts |
| **returns** | model owned by m, or nil with a configuration error on m's memory tape when the dimensions are refused |

### build_packed

```mach
pub fun build_packed(m: *smll.nn.Model, c: Config, format: smll.quant.Format) *Llama
```

register a deferred inference model whose block projections are blank packed matrices filled by a loader

| Parameter | |
| :--- | :--- |
| `m` | initialized model, placed where the dense and packed weights should live |
| `c` | dimensions valid accepts |
| `format` | packed code width for every block projection |
| **returns** | model owned by m, or nil with a configuration error on m's memory tape when refused |

### build_packed_with

```mach
pub fun build_packed_with(
    m: *smll.nn.Model,
    c: Config,
    choose: fun(ptr, usize, *Formats) u1,
    context: ptr) *Llama
```

register a deferred inference model whose block projections are blank packed matrices whose per-layer formats
come from choose(context, layer, ?formats)

| Parameter | |
| :--- | :--- |
| `m` | initialized model with no registrations, placed where the dense and packed weights should live |
| `c` | dimensions valid accepts |
| `choose` | callback filling formats for each layer index in 0..c.layers, returning zero to abort |
| `context` | opaque pointer forwarded to choose |
| **returns** | model owned by m, or nil with a configuration error on m's memory tape when refused |

### pack

```mach
pub fun pack(m: *smll.nn.Model, source: *Llama, format: smll.quant.Format) *Llama
```

copy a model for inference with every projection of its blocks packed to eight or four bits

the copy shares nothing with the source, whose nn.Model may be released afterwards. embeddings, normalizations and an
output projection are copied dense in the precision m was placed in, a tied output stays the embedding table, and
adapters are copied dense too and still apply. more can be added with adapt. a training tape is refused, and saving m
writes only the dense parameters

the source may be on another device, so a large model can load on the host and pack onto a smaller device

| Parameter | |
| :--- | :--- |
| `m` | initialized model with no registrations, placed where the copy should live |
| `source` | loaded model with dense projections |
| `format` | packed code width |
| **returns** | model owned by m, or nil with the error on m's memory tape |

### bytes

```mach
pub fun bytes(l: *Llama) usize
```

device storage of a model's weights, dense and packed, without gradients or sessions

| Parameter | |
| :--- | :--- |
| `l` | model |
| **returns** | bytes, counting a tied output once |

### attention

```mach
pub fun attention() Targets
```

the query and value projections, the pair adapters are most often trained on

| Parameter | |
| :--- | :--- |
| **returns** | targets naming q and v |

### every

```mach
pub fun every() Targets
```

every projection of a block

| Parameter | |
| :--- | :--- |
| **returns** | targets naming all seven |

### adapt

```mach
pub fun adapt(m: *smll.nn.Model, l: *Llama, targets: Targets, rank: usize, alpha: f64) u1
```

train low-rank adapters on a model in place of its weights. each chosen projection of every block gets an
nn.Lora, registered on m under the names PEFT gives a LoRA adapter of a Hugging Face Llama checkpoint:
base_model.model.model.layers.\<n>.self_attn.q_proj.lora_A.weight and so on. a fresh adapter changes nothing

m is usually a model of its own: freeze the base with nn.freeze_all, give m's parameters to the optimizer, and
safetensors.save(m) writes the adapters alone, as PEFT's adapter_model.safetensors holds them

| Parameter | |
| :--- | :--- |
| `m` | initialized model on the device of the base, owning the adapters |
| `l` | model to adapt |
| `targets` | projections to adapt, at least one and none adapted already |
| `rank` | positive rank of every correction |
| `alpha` | positive strength, each correction is scaled by alpha / rank |
| **returns** | one on success, zero with the error on m's memory tape |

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

feed a sequence, reusing any shared prefix held by the session, and report the scores of the token that follows it

the session compares ids with the tokens it holds and computes only what follows their shared prefix, in causal chunks of up to 512 tokens. the last token is always computed, so a sequence may be shorter than the one before it or the same. a sequence that is empty, longer than s.capacity or holds an id outside the vocabulary fails with T.Error.bounds and changes nothing. a failed pass leaves the shared prefix held

| Parameter | |
| :--- | :--- |
| `s` | open session |
| `ids` | count token ids below the vocabulary |
| `count` | length of the sequence, from 1 to s.capacity |
| `scores` | receives one score per vocabulary entry for the token after the sequence |
| **returns** | one on success, zero with the failure on s.work |

### state_bytes

```mach
pub fun state_bytes(s: *Session, count: usize) usize
```

host bytes needed by save and restore for count positions of a session, in its own precision

| Parameter | |
| :--- | :--- |
| `s` | open session |
| `count` | number of positions |
| **returns** | byte count across every layer's keys and values, or zero when s is invalid or the product overflows |

### save

```mach
pub fun save(s: *Session, first: usize, count: usize, ids: *usize, out: ptr, size: usize) u1
```

copy the keys, values and token ids of count held positions starting at first into host memory

each layer writes count key rows followed by count value rows in the session's precision, so size must be at least state_bytes(s, count). invalid arguments fail with T.Error.bounds and leave the session unchanged

| Parameter | |
| :--- | :--- |
| `s` | open session |
| `first` | first held position to save |
| `count` | positive number of positions, with first + count at most s.seen |
| `ids` | receives count token ids |
| `out` | receives the keys and values |
| `size` | bytes writable at out |
| **returns** | one on success, zero with the failure on s.work |

### restore

```mach
pub fun restore(s: *Session, first: usize, count: usize, ids: *usize, data: ptr, size: usize) u1
```

copy the keys, values and token ids of count positions from host memory into a session starting at first

data holds count key rows followed by count value rows per layer in the session's precision, with size at least state_bytes(s, count). s.seen becomes first + count, discarding any positions past the restored range. invalid arguments fail with T.Error.bounds and change nothing; a failed transfer leaves positions 0..first held

| Parameter | |
| :--- | :--- |
| `s` | open session |
| `first` | position to restore at, at most s.seen |
| `count` | positive number of positions, with first + count at most s.capacity |
| `ids` | count token ids below the vocabulary |
| `data` | keys and values to upload |
| `size` | bytes readable at data |
| **returns** | one on success, zero with the failure on s.work |

