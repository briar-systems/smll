[smll](../README.md) / [models](README.md) / **whisper**

# smll.models.whisper

Whisper speech recognition models: an encoder of two convolutions and attention blocks over log-mel features, and
a decoder that attends to its own tokens and to the encoder, under the parameter names Hugging Face publishes, so
safetensors.load fills them. smll.data.audio computes the features

Source: [`src/models/whisper.mach`](../../../src/models/whisper.mach)

Uses types from [`smll.nn`](../nn.md), [`smll.tensor`](../tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Config`](#config) | `rec` | dimensions of a model, as a Hugging Face config.json states them |
| [`Rules`](#rules) | `rec` | how a transcription is decoded, as config.json states it |
| [`Listener`](#listener) | `rec` | one encoder block: attention, then a perceptron, each read through a normalization and added to its input |
| [`Speaker`](#speaker) | `rec` | one decoder block: attention to the tokens so far, attention to the encoder, then a perceptron |
| [`Whisper`](#whisper) | `rec` | a model registered on a model |
| [`Heard`](#heard) | `rec` | what a decoder needs of a batch of audio |

| Functions | |
| :--- | :--- |
| [`valid`](#valid) | whether dimensions describe a model build accepts |
| [`read`](#read) | read the dimensions from a Hugging Face config.json |
| [`rules`](#rules-1) | read how a model's transcriptions are decoded from its config.json: decoder_start_token_id, forced_decoder_ids, suppress_tokens, begin_suppress_tokens and eos_token_id |
| [`release`](#release) | free the lists of decoding rules |
| [`build`](#build) | register a model under the parameter names of a Hugging Face WhisperForConditionalGeneration: model.encoder.conv1.weight, model.decoder.layers.\<n>.encoder_attn.q_proj.weight and so on, with the output projection tied to the token vectors |
| [`encode`](#encode) | the state of every encoder position for a batch of recordings |
| [`hear`](#hear) | encode a batch of recordings and prepare what every decoder block attends to, so that decoding a token costs no pass over the audio |
| [`decode`](#decode) | scores of the next token after every position of whole token sequences, for training and evaluation |
| [`likeliest`](#likeliest) | which of some tokens is likeliest to follow a sequence |
| [`transcribe`](#transcribe) | decode one recording greedily: start from the rules' prefix and pick the likeliest allowed token until the stop token or a limit |

---

## Types

### Config

```mach
pub rec Config {
    vocabulary: usize;
    width:      usize;
    mels:       usize;
    frames:     usize;
    positions:  usize;
    heard:      usize;
    hearing:    usize;
    listening:  usize;
    spoken:     usize;
    speaking:   usize;
    telling:    usize;
}
```

dimensions of a model, as a Hugging Face config.json states them

| Field | Type | |
| :--- | :--- | :--- |
| `vocabulary` | `usize` | tokens, vocab_size |
| `width` | `usize` | features per position in both halves, d_model |
| `mels` | `usize` | frequency bands of the features, num_mel_bins |
| `frames` | `usize` | positions the encoder holds, half the feature frames, max_source_positions |
| `positions` | `usize` | longest token sequence, max_target_positions |
| `heard` | `usize` | encoder blocks, encoder_layers |
| `hearing` | `usize` | encoder attention heads, encoder_attention_heads |
| `listening` | `usize` | width of the encoder perceptron, encoder_ffn_dim |
| `spoken` | `usize` | decoder blocks, decoder_layers |
| `speaking` | `usize` | decoder attention heads, decoder_attention_heads |
| `telling` | `usize` | width of the decoder perceptron, decoder_ffn_dim |

### Rules

```mach
pub rec Rules {
    prefix: Vector[usize];
    never:  Vector[usize];
    first:  Vector[usize];
    stop:   usize;
}
```

how a transcription is decoded, as config.json states it

| Field | Type | |
| :--- | :--- | :--- |
| `prefix` | `Vector[usize]` | the tokens every transcription opens with: the start token, then the language and task tokens |
| `never` | `Vector[usize]` | tokens that are never picked, suppress_tokens |
| `first` | `Vector[usize]` | tokens that are not picked first, begin_suppress_tokens |
| `stop` | `usize` | the token that ends a transcription, eos_token_id |

### Listener

```mach
pub rec Listener {
    attention: Attention;
    before:    *smll.nn.LayerNorm;
    expand:    *smll.nn.Linear;
    reduce:    *smll.nn.Linear;
    norm:      *smll.nn.LayerNorm;
}
```

one encoder block: attention, then a perceptron, each read through a normalization and added to its input

| Field | Type | |
| :--- | :--- | :--- |
| `attention` | `Attention` | self_attn |
| `before` | `*smll.nn.LayerNorm` | self_attn_layer_norm |
| `expand` | `*smll.nn.Linear` | fc1 |
| `reduce` | `*smll.nn.Linear` | fc2 |
| `norm` | `*smll.nn.LayerNorm` | final_layer_norm |

### Speaker

```mach
pub rec Speaker {
    attention: Attention;
    before:    *smll.nn.LayerNorm;
    source:    Attention;
    between:   *smll.nn.LayerNorm;
    expand:    *smll.nn.Linear;
    reduce:    *smll.nn.Linear;
    norm:      *smll.nn.LayerNorm;
}
```

one decoder block: attention to the tokens so far, attention to the encoder, then a perceptron

| Field | Type | |
| :--- | :--- | :--- |
| `attention` | `Attention` | self_attn |
| `before` | `*smll.nn.LayerNorm` | self_attn_layer_norm |
| `source` | `Attention` | encoder_attn |
| `between` | `*smll.nn.LayerNorm` | encoder_attn_layer_norm |
| `expand` | `*smll.nn.Linear` | fc1 |
| `reduce` | `*smll.nn.Linear` | fc2 |
| `norm` | `*smll.nn.LayerNorm` | final_layer_norm |

### Whisper

```mach
pub rec Whisper {
    config:    Config;
    first:     *smll.nn.Conv1d;
    second:    *smll.nn.Conv1d;
    places:    *smll.nn.Parameter;
    listeners: *Listener;
    heard:     *smll.nn.LayerNorm;
    tokens:    *smll.nn.Embedding;
    steps:     *smll.nn.Embedding;
    speakers:  *Speaker;
    norm:      *smll.nn.LayerNorm;
}
```

a model registered on a model

| Field | Type | |
| :--- | :--- | :--- |
| `config` | `Config` | dimensions it was built with |
| `first` | `*smll.nn.Conv1d` | filters over the features, model.encoder.conv1 |
| `second` | `*smll.nn.Conv1d` | filters that halve the frame rate, model.encoder.conv2 |
| `places` | `*smll.nn.Parameter` | fixed position codes of the encoder, model.encoder.embed_positions.weight |
| `listeners` | `*Listener` | config.heard encoder blocks |
| `heard` | `*smll.nn.LayerNorm` | normalization of the encoder's result, model.encoder.layer_norm |
| `tokens` | `*smll.nn.Embedding` | token vectors and the output projection, model.decoder.embed_tokens |
| `steps` | `*smll.nn.Embedding` | learned position vectors of the decoder, model.decoder.embed_positions |
| `speakers` | `*Speaker` | config.spoken decoder blocks |
| `norm` | `*smll.nn.LayerNorm` | normalization before the output projection, model.decoder.layer_norm |

### Heard

```mach
pub rec Heard {
    states: *smll.tensor.Tensor;
    keys:   **smll.tensor.Tensor;
    values: **smll.tensor.Tensor;
    batch:  usize;
}
```

what a decoder needs of a batch of audio

| Field | Type | |
| :--- | :--- | :--- |
| `states` | `*smll.tensor.Tensor` | the encoder's result, shaped [batch, frames, width] |
| `keys` | `**smll.tensor.Tensor` | what each decoder block attends to, one tensor shaped [batch, frames, width] per block |
| `values` | `**smll.tensor.Tensor` | what each decoder block reads there, likewise |
| `batch` | `usize` | number of recordings |

## Functions

### valid

```mach
pub fun valid(c: Config) u1
```

whether dimensions describe a model build accepts

| Parameter | |
| :--- | :--- |
| `c` | dimensions |
| **returns** | one when every count is positive and each half's heads divide the width, which must be even |

### read

```mach
pub fun read(a: *std.allocator.Allocator, path: Path, out: *Config) u1
```

read the dimensions from a Hugging Face config.json

| Parameter | |
| :--- | :--- |
| `a` | allocator for the file and its parse, released before returning |
| `path` | config.json of a Whisper model |
| `out` | receives the dimensions |
| **returns** | one on success, zero when the file is unreadable, lacks a field, names an activation other than gelu or states dimensions valid refuses |

### rules

```mach
pub fun rules(a: *std.allocator.Allocator, path: Path, out: *Rules) u1
```

read how a model's transcriptions are decoded from its config.json: decoder_start_token_id, forced_decoder_ids,
suppress_tokens, begin_suppress_tokens and eos_token_id

| Parameter | |
| :--- | :--- |
| `a` | allocator for the file, its parse and the lists, which release frees |
| `path` | config.json of a Whisper model |
| `out` | uninitialized destination |
| **returns** | one on success, zero with nothing held when the file is unreadable or a field is malformed |

### release

```mach
pub fun release(r: *Rules)
```

free the lists of decoding rules

| Parameter | |
| :--- | :--- |
| `r` | rules that rules filled |

### build

```mach
pub fun build(m: *smll.nn.Model, c: Config) *Whisper
```

register a model under the parameter names of a Hugging Face WhisperForConditionalGeneration:
model.encoder.conv1.weight, model.decoder.layers.\<n>.encoder_attn.q_proj.weight and so on, with the output
projection tied to the token vectors. safetensors.load then fills it from a published model.safetensors

| Parameter | |
| :--- | :--- |
| `m` | initialized model, placed where the parameters should live |
| `c` | dimensions valid accepts |
| **returns** | model owned by m, or nil with a configuration error on m's memory tape when the dimensions are refused |

### encode

```mach
pub fun encode(t: *smll.tensor.Tape, w: *Whisper, features: *smll.tensor.Tensor) *smll.tensor.Tensor
```

the state of every encoder position for a batch of recordings

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result. on a training tape the result carries gradients to every encoder parameter |
| `w` | model |
| `features` | log-mel features shaped [batch, mels, 2 frames], from smll.data.audio |
| **returns** | states shaped [batch, frames, width], or nil on failure |

### hear

```mach
pub fun hear(t: *smll.tensor.Tape, w: *Whisper, features: *smll.tensor.Tensor) *Heard
```

encode a batch of recordings and prepare what every decoder block attends to, so that decoding a token costs
no pass over the audio

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result, which must not be reset while the result is decoded from |
| `w` | model |
| `features` | log-mel features shaped [batch, mels, 2 frames], from smll.data.audio |
| **returns** | what the decoder needs, or nil on failure |

### decode

```mach
pub fun decode(t: *smll.tensor.Tape, w: *Whisper, h: *Heard, tokens: *smll.tensor.Tensor) *smll.tensor.Tensor
```

scores of the next token after every position of whole token sequences, for training and evaluation

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result. on a training tape the result carries gradients to every decoder parameter, and to the encoder's when h was heard on this tape |
| `w` | model |
| `h` | what the decoder needs of the audio, from hear, on this tape or another that is still live |
| `tokens` | int32 vector of h.batch equal-length sequences back to back, from T.indices |
| **returns** | scores shaped [batch, positions, vocabulary], position p of a sequence seeing only tokens up to p, or nil on failure |

### likeliest

```mach
pub fun likeliest(work: *smll.tensor.Tape, w: *Whisper, h: *Heard, ids: *usize, count: usize, among: *usize, choices: usize) usize
```

which of some tokens is likeliest to follow a sequence. the language of a recording is the likeliest language
token after the start token

| Parameter | |
| :--- | :--- |
| `work` | inference tape other than the one h lives on, reset first |
| `w` | model |
| `h` | what the decoder needs of one recording, from hear |
| `ids` | count tokens so far |
| `count` | positive number of tokens, at most the model's positions |
| `among` | choices token ids below the vocabulary |
| `choices` | positive number of them |
| **returns** | index into among, the lowest when several are as likely, or choices on failure with the error on the work tape |

### transcribe

```mach
pub fun transcribe(work: *smll.tensor.Tape, w: *Whisper, h: *Heard, r: *Rules, limit: usize, out: *Vector[usize]) u1
```

decode one recording greedily: start from the rules' prefix and pick the likeliest allowed token until the stop
token or a limit. the keys and values of the tokens so far are kept, so each token costs one position

| Parameter | |
| :--- | :--- |
| `work` | inference tape other than the one h lives on, reset before every token and at the end |
| `w` | model |
| `h` | what the decoder needs of one recording, from hear |
| `r` | the prefix, the forbidden tokens and the stop token |
| `limit` | the most tokens to pick, which the model's positions bound further |
| `out` | caller-owned vector that receives the picked tokens, without the prefix and the stop token |
| **returns** | one on success, zero with out unchanged on failure, with the error on the work tape |

