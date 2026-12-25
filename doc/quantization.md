# INT8 and INT4 weights

[Documentation](README.md) · [API reference](smll/quant.md)

A packed matrix stores the weights of a linear projection in eight or four bits. Activations and results stay floating point, and the weights are decoded as they are multiplied, so they never exist dense while the model runs. This saves memory, and on the CPU and Vulkan it makes generating text faster. It is for inference only.

## Choose a format

| | Bytes for 32 weights | Against binary32 | Against 16-bit weights |
| --- | --- | --- | --- |
| `quant.Format.int8{}` | 36 | 28% | 56% |
| `quant.Format.int4{}` | 20 | 16% | 31% |
| `quant.Format.int4_min{}` | 20 | 16% | 31% |

Start with INT8. In [our measurements](devices.md#packed-weights) it changed the perplexity of SmolLM2 by less than 0.5%. The whole model takes 30% to 40% less memory in INT4 than in INT8 and runs at about the same speed, but INT4 raised perplexity by 13% on the 1.7B model and 23% on the 135M one, and by more on text a model had memorized. Check it on your own text first.

Packing pays for products of one row, which is what generating a token at a time does. For long prompts and large batches a dense product is as fast or somewhat faster.

## How weights are stored

Each row is split into blocks of 32 consecutive input weights, and the padding of a partial last block takes space like any other weight. Trailing padded codes of a partial last block mean nothing (no kernel may read them; activations beyond `inner` must be zeroed or omitted).

Every `int8` or `int4` block has one binary32 scale, which may be negative, followed by its codes as unsigned bytes (`scale * (code - zero)`). The top code (`255` for INT8, standing for `+128`, and `15` for INT4, standing for `+8`) is valid and decoded by every backend. `quant.pack` writes positive scales, each the block's largest magnitude divided by 127 for INT8 or by 7 for INT4. It rounds ties away from zero to codes `-127..127` or `-7..7`, using a scale of one for a block of zeros. Direct block transcoding (`Q4_0 -> int4` and `Q8_0 -> int8`) may emit negative scales and the top code losslessly. A weight that is infinite or not a number is refused.

Every `int4_min` block also takes 20 bytes (five 32-bit words). Word 0 holds `scale` in the low 16 bits and `min` in the high 16 bits, both as `bfloat16` rounded to nearest-even; words 1..4 hold unsigned 4-bit codes `0..15` in the same nibble plane order as `int4`, and each weight decodes as `scale * code + min`. `quant.pack` starts from the `bfloat16`-rounded range header `(scale, min)` and tries least-squares refits from tighter `lo`- and `hi`-anchored scales (`span / 15.5`), compensating `min` after rounding `scale` to `bfloat16`, and keeps whichever rounded header produces the lowest squared error. A `Q4_K_M` file is still clearly better than packing dense weights with `quant.pack`. An equal-weight block stores `scale = 1.0`, codes `0`, and `min = bfloat(weight)`. Trailing padded codes of a partial last block mean nothing (no kernel may read them; activations beyond `inner` must be zeroed or omitted). `quant.pack` rejects non-finite weights, non-finite `hi - lo` spans (`hi - lo` must fit in finite `binary32`), and values overflowing `bfloat16`. smll-be-vulkan supports `int4_min` from 0.9.0.

`quant.supports(d, format)` reports whether device `d` multiplies by `format` in at least one real precision via `backend.supports`. `quant.blank(t, outputs, inputs, format)` allocates an uninitialized `Matrix` on `t` (refusing unsupported formats with `T.Error.backend`), and `quant.write(m, first, rows, words)` copies packed host rows into it. `quant.pack` builds on both helpers and therefore also refuses unsupported formats with `T.Error.backend` before allocating scratch or downloading weights.

[`smll.backend.packing`](smll/backend/packing.md) gives the exact words, for a backend that computes on them.

## Pack a linear layer

`quant.pack` takes a dense `[outputs, inputs]` matrix in any real precision. That is how `nn.linear` stores its weight.

```mach
use smll.quant;

var small: T.Tape;
if (!T.init(?small, 0)) { ret 1; }
fin { T.dnit(?small); }
if (!T.place(?small, device)) { ret 2; }

val packed: *quant.Matrix = quant.pack(?small, layer.weight.value, quant.Format.int8{});
if (packed == nil) { ret 3; }

val y: *T.Tensor = quant.linear(?t, x, packed, T.bind(?t, layer.bias.value));
if (y == nil) { ret 4; }
```

`small` owns the packed matrix, so keep it alive for as long as you multiply by it, and do not reset it. It must be on the device that computes, and `x` and the bias must be on the same one. The dense weight may be on another device. Once `quant.pack` returns, nothing refers to the dense weight, and its model can be released. Copy the bias first if you release the model that owns it.

`x` is `[..., inputs]` on an inference tape and may be binary16, bfloat16 or binary32, or binary64 on the host. On a tape with `autocast` set, `x` is rounded to that precision first and the result stays in it, as for a dense product. Vulkan runs the 16-bit ones at full speed. The host has fast kernels only for binary32, so use that there. A training tape is refused, because no gradient passes through a packed matrix.

## Pack a Llama model

`llama.pack` packs the seven projections of every block and copies the rest dense. This loads the published weights on the host and packs them onto the device, so the device never holds the dense model.

```mach
var small: nn.Model;
if (!nn.init(?small, 0)) { ret 5; }
fin { nn.dnit(?small); }
if (!nn.place(?small, device, B.DType.bfloat{})) { ret 6; }

var net: *llama.Llama = nil;
{
    var source: nn.Model;
    if (!nn.init(?source, 0)) { ret 7; }
    fin { nn.dnit(?source); }
    if (!nn.place(?source, ?cpu.HOST, B.DType.bfloat{}) || !nn.defer(?source)) { ret 8; }

    val dense: *llama.Llama = llama.build(?source, shape);
    if (dense == nil || !safetensors.load(?source, weights)) { ret 9; }
    net = llama.pack(?small, dense, quant.Format.int4{});
}
if (net == nil) { ret 10; }

var s: llama.Session;
if (!llama.open(?s, net, B.DType.single{}, 512)) { ret 11; }
fin { llama.close(?s); }
if (!llama.feed(?s, ids, count, scores)) { ret 12; }
```

The source is released at the closing brace, before the session opens. `small` must stay alive while `net` is in use. The embeddings, the normalizations, a separate output projection and any adapters stay dense in the precision `small` was placed in, `bfloat` here. `llama.bytes(net)` reports what the weights take.

The [chat demo](../demo/chat/README.md) and the [evaluation demo](../demo/eval/README.md) both accept `--pack int8|int4|int4-min`, with the evaluation demo measuring the quality and speed on your own text.

## Pack directly from GGUF

When loading a GGUF v3 Llama model for inference, call `llama_gguf.build_packed_gguf(?small, ?file, ?net)` to pick each projection's format from its GGUF tensor type via `gguf.packed_format` (`Q4_0` to `int4`; `Q4_1` and `Q4_K` to `int4_min`; `Q8_0`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `F32`, `F16`, and `BF16` to `int8`) without allocating dense projection weights, then fill it with `llama_gguf.load_gguf(?small, net, ?file)`. Use `llama.build_packed_with(?small, shape, choose, context)` to supply custom per-layer formats via a `llama.Formats` callback, or `llama.build_packed(?small, shape, format)` for a single format across every block projection:

```mach
var file: gguf.File;
val opened: err[gguf.Error] = gguf.open(?file, "model.gguf");
if (sel opened.err) { ret 1; }
fin { gguf.dnit(?file); }

var small: nn.Model;
if (!nn.init(?small, 0) || !nn.place(?small, device, B.DType.bfloat{})) { ret 2; }
fin { nn.dnit(?small); }

var net: *llama.Llama = nil;
val built: err[gguf.Error] = llama_gguf.build_packed_gguf(?small, ?file, ?net);
if (sel built.err) { ret 3; }
val loaded: err[gguf.Error] = llama_gguf.load_gguf(?small, net, ?file);
if (sel loaded.err) { ret 4; }
```

`build_packed_gguf` validates the model metadata, tensor count, and every expected tensor's existence and loadability before allocating on `small`, leaving `small` and `@net` unchanged on failure. `small` must be placed on the target device and dense precision. Embeddings, normalizations, and an untied output head load dense in `small`'s precision; block projections are validated in binary32 (checking scale finiteness, plus minimum finiteness for `Q4_1`, `Q5_1`, `Q4_K`, and `Q5_K`, and the trailing scale at byte offset 208 for `Q6_K`) and packed into their preallocated `quant.Matrix` slots with `gguf.pack_tensor(?file, info, mat, head_dim)` (passing `head_dim > 0` to unpermute interleaved RoPE rows in `attn_q` and `attn_k`). `Q4_0` to `int4` and `Q8_0` to `int8` are the lossless direct block transcodes, with no float buffer and no fallback: they negate the scale and complement the codes (`~byte` for `Q4_0`, `byte ^ 0x7f` for `Q8_0`), preserving `-8` and `-128` via the top codes `15` and `255`. `Q4_1` and `Q4_K` map to `int4_min` and transcode directly with no float buffer, keeping their original 4-bit codes and rounding only `(scale, min)` to `bfloat16` (rounded to nearest-even, refusing non-finite rounded values). `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, floating-point types, and mismatched quantized targets (such as `Q4_0` to `int8`, `Q8_0` to `int4`, or `Q4_1`/`Q4_K` to `int4`/`int8`) stream through bounded chunks into `quant.Matrix`. Validation runs before any write, so validation failures leave `small` unchanged or unloaded.
