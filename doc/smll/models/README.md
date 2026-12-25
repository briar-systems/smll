[smll](../README.md) / **models**

# smll.models

| Module | |
| :--- | :--- |
| [`bert`](bert.md) | BERT-style encoders: learned positions and segments, blocks of bidirectional attention and a GELU perceptron normalized after each, under the parameter names Hugging Face publishes, so safetensors.load fills them |
| [`config`](config.md) | shared readers for Hugging Face model configurations |
| [`llama`](llama.md) | Llama-style decoder language models: pre-normalized blocks of rotary attention with grouped key and value heads and a gated perceptron, under the parameter names Hugging Face publishes, so safetensors.load fills them |
| [`llama_batch`](llama_batch.md) | several generations at once, whose keys and values share one pool of blocks on the device |
| [`llama_cache`](llama_cache.md) | keys and values of past conversations in host memory, for sessions that take turns between several of them |
| [`llama_gguf`](llama_gguf.md) | standalone GGUF v3 loader for Llama-style models using only the public llama and gguf APIs |
| [`prefix`](prefix.md) | sequences of tokens in whole blocks, in a tree where they share what they begin with |
| [`resnet`](resnet.md) | residual image classifiers in torchvision's structure: a strided stem, four stages of residual blocks, a mean over each channel and a linear classifier, under the parameter names torchvision and timm publish, so safetensors.load fills them |
| [`rope`](rope.md) | rotary position frequencies and the ways published models stretch them to longer contexts |
| [`whisper`](whisper.md) | Whisper speech recognition models: an encoder of two convolutions and attention blocks over log-mel features, and a decoder that attends to its own tokens and to the encoder, under the parameter names Hugging Face publishes, so safetensors.load fills them |

