# SMLL

The simple machine learning library for [Mach](https://github.com/briar-systems/mach).

Build models with ordinary Mach records and functions. SMLL tracks tensor operations, computes gradients and updates parameters on the CPU or a Vulkan GPU. You choose the device and precision.

## Train your first model

With Mach 8.24.10 or newer installed, run the XOR classifier from the repository root. It trains a small network from scratch and checks all four predictions. No dataset or GPU is required.

```sh
mach dep pull .
mach dep pull demo/xor
mach build demo/xor
mach run demo/xor
```

Read the [XOR source](demo/xor/src/main.mach) or follow [one training step](doc/training.md#one-training-step).

## Explore the demos

| Goal | Start here |
| --- | --- |
| Train and save a model | [Regression](demo/regression) · [MNIST](demo/mnist) |
| Train a tokenizer and language model from scratch | [Tiny Llama](demo/llm) |
| Generate and fine-tune text | [Shakespeare](demo/shakespeare) · [SmolLM2](demo/chat) · [LoRA](demo/finetune) |
| Work with images | [ResNet](demo/resnet) · [Diffusion](demo/diffusion) |
| Search text or transcribe speech | [Sentence embeddings](demo/embed) · [Whisper](demo/whisper) |
| Measure performance | [CPU](demo/bench) · [Vulkan](demo/vulkan) · [Against PyTorch](demo/compare) |

[Setup, downloads and run commands](doc/examples.md)

## [Documentation](doc/README.md)

- [Use SMLL in your project](doc/install.md)
- [Training, autograd and optimizers](doc/training.md)
- [Data, models and saving weights](doc/models.md)
- [Coming from PyTorch](doc/pytorch.md)
- [Devices, benchmarks and limitations](doc/devices.md)
- [API reference](doc/smll/README.md) · [Vulkan backend](https://github.com/briar-systems/smll-be-vulkan)

Run `mach test .` to test the library. Edit API comments in `src/` and regenerate the reference with `mach doc .`.

## License

SMLL is released under the [MIT License](LICENSE).
