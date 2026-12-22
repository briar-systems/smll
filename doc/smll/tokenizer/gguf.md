[smll](../README.md) / [tokenizer](README.md) / **gguf**

# smll.tokenizer.gguf

GGUF v3 loader for GPT-2, SmolLM2 and Llama 3 byte-level BPE tokenizers

Source: [`src/tokenizer/gguf.mach`](../../../src/tokenizer/gguf.mach)

Uses types from [`smll.gguf`](../gguf.md), [`smll.tokenizer`](../tokenizer.md).

| Type | | |
| :--- | :--- | :--- |
| [`Specials`](#specials) | `rec` | special token ids and framing flags from a GGUF file |

| Functions | |
| :--- | :--- |
| [`load`](#load) | load a byte-level BPE tokenizer from an open GGUF v3 file |

---

## Types

### Specials

```mach
pub rec Specials {
    bos:     opt[usize];
    eos:     opt[usize];
    unk:     opt[usize];
    add_bos: u1;
    add_eos: u1;
}
```

special token ids and framing flags from a GGUF file. ids the file omits are none

## Functions

### load

```mach
pub fun load(tok: *smll.tokenizer.Tokenizer, f: *smll.gguf.File, out_specials: *Specials) err[smll.gguf.Error]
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

