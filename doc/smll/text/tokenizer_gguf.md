[smll](../README.md) / [text](README.md) / **tokenizer_gguf**

# smll.text.tokenizer_gguf

GGUF v3 loader for GPT-2, SmolLM2 and Llama 3 byte-level BPE tokenizers

Source: [`src/text/tokenizer_gguf.mach`](../../../src/text/tokenizer_gguf.mach)

Uses types from [`smll.format.gguf`](../format/gguf.md), [`smll.text.tokenizer`](tokenizer.md).

| Functions | |
| :--- | :--- |
| [`load`](#load) | load a byte-level BPE tokenizer from an open GGUF v3 file |

---

## Functions

### load

```mach
pub fun load(tok: *smll.text.tokenizer.Tokenizer, f: *smll.format.gguf.File, out_specials: *Specials) err[smll.format.gguf.Error]
```

load a byte-level BPE tokenizer from an open GGUF v3 file

accepts tokenizer.ggml.model "gpt2" with pre-tokenizer absent/"gpt-2", "smollm", or
"llama-bpe"/"llama3"/"llama-v3". rejects other pre-tokenizers, normalization flags and
malformed byte tokens. writes out_specials only on success; omitted ids remain none

| Parameter | |
| :--- | :--- |
| `tok` | destination, reset on entry and released with tokenizer.dnit on success |
| `f` | open GGUF file holding tokenizer.ggml.* metadata |
| `out_specials` | optional destination receiving BOS, EOS, UNK and add_bos/add_eos flags |
| **returns** | ok on success, or the gguf.Error explaining the refusal with nothing held |

## Forwards

| Name | Kind | From | |
| :--- | :--- | :--- | :--- |
| `Specials` | `rec` | [`smll.text.tokenizer_meta.Specials`](tokenizer_meta.md#specials) | special token ids and framing flags from a GGUF file |

