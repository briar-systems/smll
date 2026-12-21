[smll](../README.md) / [models](README.md) / **bert**

# smll.models.bert

BERT-style encoders: learned positions and segments, blocks of bidirectional attention and a GELU perceptron
normalized after each, under the parameter names Hugging Face publishes, so safetensors.load fills them. the
sentence-embedding models built on BERT and MiniLM are this encoder with a pooling over its hidden states

Source: [`src/models/bert.mach`](../../../src/models/bert.mach)

Uses types from [`smll.nn`](../nn.md), [`smll.tensor`](../tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Config`](#config) | `rec` | dimensions of an encoder, as a Hugging Face config.json states them |
| [`Block`](#block) | `rec` | one block: attention, then a perceptron, each added to its input and normalized |
| [`Bert`](#bert) | `rec` | an encoder registered on a model |
| [`Pooling`](#pooling) | `tag` | how one vector is taken from the hidden states of a sequence |

| Functions | |
| :--- | :--- |
| [`valid`](#valid) | whether dimensions describe an encoder build accepts |
| [`read`](#read) | read the dimensions from a Hugging Face config.json |
| [`build`](#build) | register an encoder under the parameter names of a Hugging Face BertModel: embeddings.word_embeddings.weight, encoder.layer.\<n>.attention.self.query.weight and so on |
| [`encode`](#encode) | the hidden state of every token of a batch of sequences |
| [`pool`](#pool) | one vector of unit length for each sequence, the form sentences are compared in: the dot product of two is the cosine of the angle between them |
| [`embed`](#embed) | one vector of unit length for each sequence of a batch: encode, then pool |

---

## Types

### Config

```mach
pub rec Config {
    vocabulary: usize;
    width:      usize;
    layers:     usize;
    heads:      usize;
    hidden:     usize;
    positions:  usize;
    segments:   usize;
    epsilon:    f64;
}
```

dimensions of an encoder, as a Hugging Face config.json states them

| Field | Type | |
| :--- | :--- | :--- |
| `vocabulary` | `usize` | tokens, vocab_size |
| `width` | `usize` | features per position, hidden_size |
| `layers` | `usize` | transformer blocks, num_hidden_layers |
| `heads` | `usize` | attention heads dividing the width, num_attention_heads |
| `hidden` | `usize` | width of the perceptron, intermediate_size |
| `positions` | `usize` | longest sequence, max_position_embeddings |
| `segments` | `usize` | kinds of segment a token can belong to, type_vocab_size |
| `epsilon` | `f64` | positive stabilizer of every normalization, layer_norm_eps |

### Block

```mach
pub rec Block {
    query:  *smll.nn.Linear;
    key:    *smll.nn.Linear;
    value:  *smll.nn.Linear;
    output: *smll.nn.Linear;
    mixed:  *smll.nn.LayerNorm;
    expand: *smll.nn.Linear;
    reduce: *smll.nn.Linear;
    norm:   *smll.nn.LayerNorm;
}
```

one block: attention, then a perceptron, each added to its input and normalized

| Field | Type | |
| :--- | :--- | :--- |
| `query` | `*smll.nn.Linear` | query projection, attention.self.query |
| `key` | `*smll.nn.Linear` | key projection, attention.self.key |
| `value` | `*smll.nn.Linear` | value projection, attention.self.value |
| `output` | `*smll.nn.Linear` | projection of the attended values, attention.output.dense |
| `mixed` | `*smll.nn.LayerNorm` | normalization after attention, attention.output.LayerNorm |
| `expand` | `*smll.nn.Linear` | first layer of the perceptron, intermediate.dense |
| `reduce` | `*smll.nn.Linear` | second layer of the perceptron, output.dense |
| `norm` | `*smll.nn.LayerNorm` | normalization after the perceptron, output.LayerNorm |

### Bert

```mach
pub rec Bert {
    config:   Config;
    words:    *smll.nn.Embedding;
    places:   *smll.nn.Embedding;
    segments: *smll.nn.Embedding;
    norm:     *smll.nn.LayerNorm;
    blocks:   *Block;
}
```

an encoder registered on a model

| Field | Type | |
| :--- | :--- | :--- |
| `config` | `Config` | dimensions it was built with |
| `words` | `*smll.nn.Embedding` | token vectors, embeddings.word_embeddings |
| `places` | `*smll.nn.Embedding` | position vectors, embeddings.position_embeddings |
| `segments` | `*smll.nn.Embedding` | segment vectors, embeddings.token_type_embeddings |
| `norm` | `*smll.nn.LayerNorm` | normalization of their sum, embeddings.LayerNorm |
| `blocks` | `*Block` | config.layers blocks |

### Pooling

```mach
pub tag Pooling: u8 {
    mean;
    first;
}
```

how one vector is taken from the hidden states of a sequence

| Case | Payload | |
| :--- | :--- | :--- |
| `mean` |  | the mean over its tokens, padding left out, as sentence-transformers models such as all-MiniLM use |
| `first` |  | the state of its first token, the classification token, as the BGE models use |

## Functions

### valid

```mach
pub fun valid(c: Config) u1
```

whether dimensions describe an encoder build accepts

| Parameter | |
| :--- | :--- |
| `c` | dimensions |
| **returns** | one when every count is positive, the heads divide the width and epsilon is positive |

### read

```mach
pub fun read(a: *std.allocator.Allocator, path: Path, out: *Config) u1
```

read the dimensions from a Hugging Face config.json

| Parameter | |
| :--- | :--- |
| `a` | allocator for the file and its parse, released before returning |
| `path` | config.json of a BERT-style model |
| `out` | receives the dimensions |
| **returns** | one on success, zero when the file is unreadable, lacks a field, names an activation other than gelu or states dimensions valid refuses |

### build

```mach
pub fun build(m: *smll.nn.Model, c: Config) *Bert
```

register an encoder under the parameter names of a Hugging Face BertModel: embeddings.word_embeddings.weight,
encoder.layer.\<n>.attention.self.query.weight and so on. safetensors.load then fills it from a published
model.safetensors, whose pooler, if it has one, is left unread

| Parameter | |
| :--- | :--- |
| `m` | initialized model, placed where the parameters should live |
| `c` | dimensions valid accepts |
| **returns** | encoder owned by m, or nil with a configuration error on m's memory tape when the dimensions are refused |

### encode

```mach
pub fun encode(t: *smll.tensor.Tape, b: *Bert, tokens: *smll.tensor.Tensor, segments: *smll.tensor.Tensor, lengths: *usize, batch: usize) *smll.tensor.Tensor
```

the hidden state of every token of a batch of sequences

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result. on a training tape the result carries gradients to every parameter |
| `b` | encoder |
| `tokens` | int32 vector of batch sequences back to back, each padded to the same length, from T.indices |
| `segments` | int32 vector like tokens of each token's segment, or nil when every token is in segment zero |
| `lengths` | batch valid lengths, each from one to the padded length, or nil when no sequence is padded |
| `batch` | positive number of sequences |
| **returns** | states shaped [batch, length, width], or nil on failure. a padded position has a state, which nothing valid attended to |

### pool

```mach
pub fun pool(t: *smll.tensor.Tape, hidden: *smll.tensor.Tensor, lengths: *usize, pooling: Pooling) *smll.tensor.Tensor
```

one vector of unit length for each sequence, the form sentences are compared in: the dot product of two is the
cosine of the angle between them

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `hidden` | states shaped [batch, length, width], from encode |
| `lengths` | the valid lengths encode was given, or nil when no sequence is padded |
| `pooling` | how a sequence's states become one vector |
| **returns** | vectors shaped [batch, width], or nil on failure |

### embed

```mach
pub fun embed(t: *smll.tensor.Tape, b: *Bert, tokens: *smll.tensor.Tensor, segments: *smll.tensor.Tensor, lengths: *usize, batch: usize, pooling: Pooling) *smll.tensor.Tensor
```

one vector of unit length for each sequence of a batch: encode, then pool

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result. on a training tape the result carries gradients to every parameter |
| `b` | encoder |
| `tokens` | int32 vector of batch sequences back to back, each padded to the same length, from T.indices |
| `segments` | int32 vector like tokens of each token's segment, or nil when every token is in segment zero |
| `lengths` | batch valid lengths, or nil when no sequence is padded |
| `batch` | positive number of sequences |
| `pooling` | how a sequence's states become one vector, which the model's card states |
| **returns** | vectors shaped [batch, width], or nil on failure |

