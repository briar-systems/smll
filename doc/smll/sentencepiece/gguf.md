[smll](../README.md) / [sentencepiece](README.md) / **gguf**

# smll.sentencepiece.gguf

GGUF v3 loader for Llama SentencePiece tokenizers (score-based and merge-rank variants)

Source: [`src/sentencepiece/gguf.mach`](../../../src/sentencepiece/gguf.mach)

Uses types from [`smll.gguf`](../gguf.md), [`smll.sentencepiece`](../sentencepiece.md).

| Functions | |
| :--- | :--- |
| [`load`](#load) | load a SentencePiece tokenizer from an open GGUF v3 file |

---

## Functions

### load

```mach
pub fun load(sp: *smll.sentencepiece.SentencePiece, f: *smll.gguf.File, out_specials: *Specials) err[smll.gguf.Error]
```

load a SentencePiece tokenizer from an open GGUF v3 file

accepts tokenizer.ggml.model "llama" with pre-tokenizer absent or "default". when
tokenizer.ggml.scores is absent or all equal, falls back to tokenizer.ggml.merges rank order.
writes out_specials only on success; omitted ids remain none

| Parameter | |
| :--- | :--- |
| `sp` | destination, reset on entry and released with sentencepiece.dnit on success |
| `f` | open GGUF file holding tokenizer.ggml.* metadata |
| `out_specials` | optional destination receiving BOS, EOS, UNK and add_bos/add_eos flags |
| **returns** | ok on success, or the gguf.Error explaining the refusal with nothing held |

## Forwards

| Name | Kind | From | |
| :--- | :--- | :--- | :--- |
| `Specials` | `rec` | [`smll.tokenizer.meta.Specials`](../tokenizer/meta.md#specials) | special token ids and framing flags from a GGUF file |

