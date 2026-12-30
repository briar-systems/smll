[smll](../README.md) / [models](README.md) / **llama**

# smll.models.llama

Llama-style decoder language models: pre-normalized blocks of rotary attention with grouped key and value heads
and a gated perceptron, under the parameter names Hugging Face publishes, so safetensors.load fills them

Source: [`src/models/llama.mach`](../../../src/models/llama.mach)

Uses types from [`smll.backend`](../backend.md), [`smll.models.rope`](rope.md), [`smll.nn`](../nn.md), [`smll.nn.cache`](../nn/cache.md), [`smll.nn.sample`](../nn/sample.md), [`smll.quant`](../quant.md), [`smll.tensor`](../tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Bias`](#bias) | `tag` | which projections of the attention add a learned bias |
| [`Config`](#config) | `rec` | dimensions of a model, as a Hugging Face config.json states them |
| [`Projection`](#projection) | `rec` | one projection of a block |
| [`Block`](#block) | `rec` | one transformer block |
| [`Targets`](#targets) | `rec` | the projections of every block that adapters are trained on |
| [`Formats`](#formats) | `rec` | packed format of each projection of one transformer block |
| [`Llama`](#llama) | `rec` | a model registered on an nn.Model, which owns it |
| [`Session`](#session) | `rec` | the state of one generation: the keys and values of every position fed so far, so each new token costs one position |
| [`Memory`](#memory) | `rec` | where the blocks of a pass find the keys and values of the tokens before it |

| Functions | |
| :--- | :--- |
| [`head_depth`](#head_depth) | features of one head |
| [`valid`](#valid) | whether dimensions describe a model this module can build |
| [`read`](#read) | read the dimensions from the Hugging Face config.json of a Llama, Mistral, Qwen2 or Qwen3 model |
| [`build`](#build) | register a model under the parameter names of a Hugging Face Llama checkpoint: model.embed_tokens.weight, model.layers.\<n>.self_attn.q_proj.weight and optionally lm_head.weight |
| [`build_packed`](#build_packed) | register a deferred inference model whose block projections are blank packed matrices filled by a loader |
| [`build_packed_with`](#build_packed_with) | register a deferred inference model whose block projections are blank packed matrices whose per-layer formats come from choose(context, layer, ?formats) |
| [`pack`](#pack) | copy a model for inference with every projection of its blocks packed to eight or four bits |
| [`bytes`](#bytes) | device storage of a model's weights, dense and packed, without gradients or sessions |
| [`attention`](#attention) | the query and value projections, the pair adapters are most often trained on |
| [`every`](#every) | every projection of a block |
| [`adapt`](#adapt) | train low-rank adapters on a model in place of its weights |
| [`angles`](#angles) | cosines then sines of the rotary angles of consecutive positions, shaped [count, 1, depth] to turn every head alike |
| [`mix`](#mix) | mix values by the scores of queries whose heads share the keys and values in groups |
| [`states`](#states) | what the blocks make of tokens that continue sequences held in a memory |
| [`score`](#score) | scores of the token after each of some states |
| [`logits`](#logits) | scores of the next token after every position of whole sequences, for training and evaluation |
| [`cache_supports_with`](#cache_supports_with) | whether a device can run a session whose passes compute in dtype with autocast and whose cache stores cache_dtype |
| [`cache_supports`](#cache_supports) | whether a device can run a session whose passes compute in dtype with native products and whose cache stores cache_dtype |
| [`open_with`](#open_with) | start a generation on the device the model's parameters live on, with a chosen key and value cache precision |
| [`open`](#open) | start a generation on the device the model's parameters live on |
| [`close`](#close) | release a session's tapes |
| [`restart`](#restart) | forget every position, so the next feed starts a new sequence |
| [`feed`](#feed) | feed a sequence, reusing any shared prefix held by the session, and report the scores of the token that follows it |
| [`feed_argmax`](#feed_argmax) | feed a sequence, reusing any shared prefix held by the session, and report the highest-scoring next token |
| [`feed_topk`](#feed_topk) | feed a sequence, reusing any shared prefix held by the session, and report the top k next tokens |
| [`feed_sample`](#feed_sample) | feed a sequence, reusing any shared prefix held by the session, and sample the next token |
| [`state_bytes`](#state_bytes) | host bytes that save fills and restore reads for a number of positions |
| [`save`](#save) | copy the token ids, keys and values of a range of positions to host memory |
| [`restore`](#restore) | continue a session from the token ids, keys and values that save copied from one of the same model, compute precision, product precision and cache precision |

---

## Types

### Bias

```mach
pub tag Bias: u8 {
    none;
    inputs;
    every;
}
```

which projections of the attention add a learned bias

| Case | Payload | |
| :--- | :--- | :--- |
| `none` |  | none of them |
| `inputs` |  | queries, keys and values |
| `every` |  | the output too |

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
    depth:      usize;
    bias:       Bias;
    normed:     u1;
    scaling:    smll.models.rope.Scaling;
}
```

dimensions of a model, as a Hugging Face config.json states them

| Field | Type | |
| :--- | :--- | :--- |
| `vocabulary` | `usize` | tokens, vocab_size |
| `width` | `usize` | features per position, hidden_size |
| `layers` | `usize` | transformer blocks, num_hidden_layers |
| `heads` | `usize` | query heads, num_attention_heads |
| `shared` | `usize` | key and value heads, each serving heads / shared query heads, num_key_value_heads |
| `hidden` | `usize` | width of the gated perceptron, intermediate_size |
| `epsilon` | `f64` | positive stabilizer of every normalization, rms_norm_eps |
| `untied` | `u1` | register a separate lm_head.weight instead of sharing the embedding table |
| `theta` | `f64` | base of the rotary frequencies, above one, rope_theta |
| `depth` | `usize` | even number of features of one head, head_dim, zero for an equal share of the width |
| `bias` | `Bias` | projections of the attention with a bias |
| `normed` | `u1` | normalize the queries and keys of every head before they are rotated |
| `scaling` | `smll.models.rope.Scaling` | how the rotary frequencies are stretched, rope_scaling |

### Projection

```mach
pub rec Projection {
    weight:  *smll.nn.Parameter;
    packed:  *smll.quant.Matrix;
    bias:    *smll.nn.Parameter;
    adapter: *smll.nn.Lora;
}
```

one projection of a block

| Field | Type | |
| :--- | :--- | :--- |
| `weight` | `*smll.nn.Parameter` | matrix shaped [outputs, inputs], nil when packed |
| `packed` | `*smll.quant.Matrix` | the same matrix in packed form, nil when dense |
| `bias` | `*smll.nn.Parameter` | one value added to each output, nil for none |
| `adapter` | `*smll.nn.Lora` | low-rank correction added to either, nil for none |

### Block

```mach
pub rec Block {
    input_norm: *smll.nn.RmsNorm;
    q:          Projection;
    k:          Projection;
    v:          Projection;
    o:          Projection;
    q_norm:     *smll.nn.RmsNorm;
    k_norm:     *smll.nn.RmsNorm;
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
| `q` | `Projection` | query projection, [heads * depth, width] |
| `k` | `Projection` | key projection, [shared * depth, width] |
| `v` | `Projection` | value projection, [shared * depth, width] |
| `o` | `Projection` | attention output projection, [width, heads * depth] |
| `q_norm` | `*smll.nn.RmsNorm` | normalization of each query, nil unless the model has it |
| `k_norm` | `*smll.nn.RmsNorm` | normalization of each key, nil unless the model has it |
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
    model:        *Llama;
    kept:         smll.tensor.Tape;
    work:         smll.tensor.Tape;
    held:         smll.nn.cache.Cache;
    turns:        *smll.tensor.Tensor;
    ids:          *usize;
    capacity:     usize;
    seen:         usize;
    products:     smll.backend.DType;
    cache_dtype:  smll.backend.DType;
    key_scales:   **smll.tensor.Tensor;
    value_scales: **smll.tensor.Tensor;
}
```

the state of one generation: the keys and values of every position fed so far, so each new token costs one position

| Field | Type | |
| :--- | :--- | :--- |
| `model` | `*Llama` | model the session runs |
| `kept` | `smll.tensor.Tape` | tape owning the keys, values, scales and kept token ids, never reset |
| `work` | `smll.tensor.Tape` | tape of one pass, reset before each |
| `held` | `smll.nn.cache.Cache` | rotated keys and values of every block |
| `turns` | `*smll.tensor.Tensor` | cached rotary cosines and sines on the session device |
| `ids` | `*usize` | token ids held at positions 0..seen |
| `capacity` | `usize` | positions the session can hold |
| `seen` | `usize` | positions fed so far |
| `products` | `smll.backend.DType` | effective product precision of the held positions when seen is positive |
| `cache_dtype` | `smll.backend.DType` | precision of the keys and values stored in held |
| `key_scales` | `**smll.tensor.Tensor` | one [capacity, shared] tensor per block when cache_dtype is int8, nil otherwise |
| `value_scales` | `**smll.tensor.Tensor` | likewise for values |

### Memory

```mach
pub rec Memory {
    context: ptr;
    attend:  fun(*smll.tensor.Tape, ptr, usize, *smll.tensor.Tensor, *smll.tensor.Tensor, *smll.tensor.Tensor) *smll.tensor.Tensor;
}
```

where the blocks of a pass find the keys and values of the tokens before it

attend keeps what a pass adds and mixes the values that each of its rows may see. it is given the number of the block, then queries shaped [1, rows, heads, depth], keys and values shaped [1, rows, shared, depth], queries and keys rotated, and returns a dense tensor shaped [1, rows, heads * depth], or nil on failure

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | what attend is given beside the tape |
| `attend` | `fun(*smll.tensor.Tape, ptr, usize, *smll.tensor.Tensor, *smll.tensor.Tensor, *smll.tensor.Tensor) *smll.tensor.Tensor` | attention of one block |

## Functions

### head_depth

```mach
pub fun head_depth(c: Config) usize
```

features of one head

| Parameter | |
| :--- | :--- |
| `c` | dimensions with a positive number of heads |
| **returns** | the stated depth, or an equal share of the width when none is |

### valid

```mach
pub fun valid(c: Config) u1
```

whether dimensions describe a model this module can build

| Parameter | |
| :--- | :--- |
| `c` | dimensions |
| **returns** | one when every count is positive, the heads have an even depth and form equal groups, and the constants are in range |

### read

```mach
pub fun read(a: *std.allocator.Allocator, path: Path, out: *Config) u1
```

read the dimensions from the Hugging Face config.json of a Llama, Mistral, Qwen2 or Qwen3 model

a file without a model_type is read as a Llama. attention over a sliding window is refused

| Parameter | |
| :--- | :--- |
| `a` | allocator for the file and its parse, released before returning |
| `path` | config.json |
| `out` | receives the dimensions |
| **returns** | one on success, zero on another model type, missing dimensions, or a setting this module lacks |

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

### angles

```mach
pub fun angles(t: *smll.tensor.Tape, scratch: *smll.tensor.Tape, l: *Llama, first: usize, count: usize) *smll.tensor.Tensor
```

cosines then sines of the rotary angles of consecutive positions, shaped [count, 1, depth] to turn every head alike

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `scratch` | tape for what is computed on the host, which may be t |
| `l` | model |
| `first` | first position |
| `count` | positive number of positions |
| **returns** | angle table shaped [count, 1, depth] or nil with the failure on t |

### mix

```mach
pub fun mix(t: *smll.tensor.Tape, q: *smll.tensor.Tensor, keys: *smll.tensor.Tensor, values: *smll.tensor.Tensor, first: usize, hidden: *smll.tensor.Tensor) *smll.tensor.Tensor
```

mix values by the scores of queries whose heads share the keys and values in groups

| Parameter | |
| :--- | :--- |
| `t` | tape of the operands |
| `q` | rotated queries shaped [batch, fresh, heads, depth] |
| `keys` | rotated keys shaped [batch, held, shared, depth], where shared divides heads |
| `values` | values shaped like the keys |
| `first` | keys before the one of the first query, so query i sees the first first + i + 1. one query sees every key |
| `hidden` | bias that broadcasts against scores shaped [batch, shared, group, 1, held] of one query, nil for none |
| **returns** | dense tensor shaped [batch, fresh, heads * depth], or nil on failure |

### states

```mach
pub fun states(t: *smll.tensor.Tape, l: *Llama, ids: *smll.tensor.Tensor, m: *Memory, turns: *smll.tensor.Tensor) *smll.tensor.Tensor
```

what the blocks make of tokens that continue sequences held in a memory

| Parameter | |
| :--- | :--- |
| `t` | inference tape of the pass |
| `l` | model |
| `ids` | int32 vector of tokens in any order the memory knows, from T.indices |
| `m` | keys and values of the tokens before them |
| `turns` | cosines then sines of the rotary angle of each token's position, shaped as by angles |
| **returns** | states shaped [1, tokens, width] for score, or nil on failure |

### score

```mach
pub fun score(t: *smll.tensor.Tape, l: *Llama, x: *smll.tensor.Tensor) *smll.tensor.Tensor
```

scores of the token after each of some states

| Parameter | |
| :--- | :--- |
| `t` | tape of the states |
| `l` | model |
| `x` | states shaped [1, tokens, width], nil after a failure |
| **returns** | scores shaped [1, tokens, vocabulary], or nil on failure |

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

### cache_supports_with

```mach
pub fun cache_supports_with(d: *smll.backend.Device, dtype: smll.backend.DType, autocast: smll.tensor.Autocast, cache_dtype: smll.backend.DType) u1
```

whether a device can run a session whose passes compute in dtype with autocast and whose cache stores cache_dtype

| Parameter | |
| :--- | :--- |
| `d` | live device |
| `dtype` | real compute precision |
| `autocast` | product precision policy on the session work tape |
| `cache_dtype` | real precision or int8 for quantized keys and values |
| **returns** | one when the device supports every operation the cache path submits, zero otherwise |

### cache_supports

```mach
pub fun cache_supports(d: *smll.backend.Device, dtype: smll.backend.DType, cache_dtype: smll.backend.DType) u1
```

whether a device can run a session whose passes compute in dtype with native products and whose cache stores cache_dtype

callers setting s.work.autocast should call cache_supports_with instead

| Parameter | |
| :--- | :--- |
| `d` | live device |
| `dtype` | real compute precision |
| `cache_dtype` | real precision or int8 for quantized keys and values |
| **returns** | one when the device supports every operation the native-product cache path submits, zero otherwise |

### open_with

```mach
pub fun open_with(s: *Session, l: *Llama, dtype: smll.backend.DType, cache_dtype: smll.backend.DType, capacity: usize) u1
```

start a generation on the device the model's parameters live on, with a chosen key and value cache precision

| Parameter | |
| :--- | :--- |
| `s` | uninitialized session, whose address must stay stable until close |
| `l` | model that outlives the session |
| `dtype` | real precision the passes compute in |
| `cache_dtype` | real precision or int8 for the keys and values kept in the cache |
| `capacity` | positive number of positions the session can hold |
| **returns** | one on success, zero with nothing held when memory or the device refuses |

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

the session compares ids with the tokens it holds and computes only what follows their shared prefix, in causal chunks of up to 512 tokens. a change of product precision starts the sequence over. the last token is always computed, so a sequence may be shorter than the one before it or the same. a sequence that is empty, longer than s.capacity or holds an id outside the vocabulary fails with T.Error.bounds and changes nothing. an unsupported autocast policy for the cache precision fails with T.Error.backend without changing s.seen. a failed pass leaves the shared prefix held

| Parameter | |
| :--- | :--- |
| `s` | open session |
| `ids` | count token ids below the vocabulary |
| `count` | length of the sequence, from 1 to s.capacity |
| `scores` | receives one score per vocabulary entry for the token after the sequence |
| **returns** | one on success, zero with the failure on s.work |

### feed_argmax

```mach
pub fun feed_argmax(s: *Session, ids: *usize, count: usize, next: *usize, score_out: *f64) u1
```

feed a sequence, reusing any shared prefix held by the session, and report the highest-scoring next token

selects on the device via argmax or topk(1) when supported and falls back to a host full-score download otherwise. invalid indices from the device fail closed with T.Error.backend without writing outputs or advancing s.seen

| Parameter | |
| :--- | :--- |
| `s` | open session |
| `ids` | count token ids below the vocabulary |
| `count` | length of the sequence, from 1 to s.capacity |
| `next` | receives the winning token id |
| `score_out` | optionally receives the winning score, nil to skip downloading values |
| **returns** | one on success, zero with the failure on s.work |

### feed_topk

```mach
pub fun feed_topk(s: *Session, ids: *usize, count: usize, k: usize, out_ids: *usize, out_scores: *f64) u1
```

feed a sequence, reusing any shared prefix held by the session, and report the top k next tokens

selects on the device via topk (or argmax when k is one) when supported and falls back to a host full-score download otherwise. invalid indices from the device fail closed with T.Error.backend without writing outputs or advancing s.seen

| Parameter | |
| :--- | :--- |
| `s` | open session |
| `ids` | count token ids below the vocabulary |
| `count` | length of the sequence, from 1 to s.capacity |
| `k` | number of winning tokens to return, from 1 to the model vocabulary |
| `out_ids` | receives k winning token ids in descending rank order |
| `out_scores` | optionally receives k winning scores in descending rank order, nil to skip downloading values |
| **returns** | one on success, zero with the failure on s.work |

### feed_sample

```mach
pub fun feed_sample(s: *Session, ids: *usize, count: usize, how: smll.nn.sample.Settings, rng: *std.rand.Rng, next: *usize) u1
```

feed a sequence, reusing any shared prefix held by the session, and sample the next token

greedy settings (temperature not above zero) select the best token without advancing rng and allow a nil rng. nonzero top_k selects a shortlist on the device when supported before calling sample.pick_top; zero top_k downloads full scores and calls sample.pick. invalid indices from the device fail closed with T.Error.backend without writing next, advancing rng or advancing s.seen

| Parameter | |
| :--- | :--- |
| `s` | open session |
| `ids` | count token ids below the vocabulary |
| `count` | length of the sequence, from 1 to s.capacity |
| `how` | sampling settings |
| `rng` | random stream used when how.temperature is positive |
| `next` | receives the sampled token id |
| **returns** | one on success, zero with the failure on s.work |

### state_bytes

```mach
pub fun state_bytes(s: *Session, count: usize) usize
```

host bytes that save fills and restore reads for a number of positions

| Parameter | |
| :--- | :--- |
| `s` | open session |
| `count` | positions, at most s.capacity |
| **returns** | bytes of their keys and values in every block in s.cache_dtype, plus per-(position, head) scales when int8 |

### save

```mach
pub fun save(s: *Session, first: usize, count: usize, ids: *usize, out: ptr, size: usize) u1
```

copy the token ids, keys and values of a range of positions to host memory

every block in turn leaves the keys of all the positions, then their values. when s.cache_dtype is int8, the quantized codes are followed by a second plane holding every block's key and value scales in the same order. a range the session does not hold fails with T.Error.bounds. changing product precision without feeding again fails with T.Error.configuration

| Parameter | |
| :--- | :--- |
| `s` | open session |
| `first` | first position |
| `count` | positive number of positions, first + count at most s.seen |
| `ids` | receives count token ids |
| `out` | receives state_bytes(s, count) bytes |
| `size` | bytes writable at out |
| **returns** | one on success, zero with the failure on s.work |

### restore

```mach
pub fun restore(s: *Session, first: usize, count: usize, ids: *usize, data: ptr, size: usize) u1
```

continue a session from the token ids, keys and values that save copied from one of the same model, compute precision, product precision and cache precision

the session then holds the positions before first, which must be the ones that preceded the range when it was saved, and the range. the caller must match the precision of the saved bytes. a change in product precision of the preceding positions fails with T.Error.configuration. later positions are dropped on success. a range that does not fit, leaves a gap or has an id outside the vocabulary fails with T.Error.bounds and changes nothing. a failed transfer leaves the positions before first

| Parameter | |
| :--- | :--- |
| `s` | open session |
| `first` | position of the first id, at most s.seen |
| `count` | positive number of positions, first + count at most s.capacity |
| `ids` | count token ids |
| `data` | state_bytes(s, count) bytes that save wrote |
| `size` | bytes readable at data |
| **returns** | one on success, zero with the failure on s.work |

