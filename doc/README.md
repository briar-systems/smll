# SMLL documentation

| Task | Guide |
| --- | --- |
| Build and run an example | [Demos and setup](examples.md) |
| Depend on SMLL from another project | [CPU](install.md#cpu) · [Vulkan](install.md#vulkan) |
| Move from PyTorch | [API equivalents and parameter layouts](pytorch.md) |
| Train a model | [One step](training.md#one-training-step) · [Losses](training.md#losses-and-layers) · [Optimizers](training.md#optimizers-and-schedules) · [Mixed precision](training.md#mixed-precision-training) |
| Manage memory | [Tape ownership](training.md#ownership-and-failure) · [Checkpointing](training.md#gradient-checkpointing) |
| Prepare inputs | [Datasets](models.md#data) · [Text and tokenizers](models.md#text) |
| Load a pretrained model | [Images](models.md#image-models) · [Sentence encoders](models.md#sentence-encoders) · [Speech](models.md#speech) · [Language models](models.md#language-models) |
| Run a model in less memory | [INT8 and INT4 weights](quantization.md) · [Measurements](devices.md#packed-weights) |
| Save or resume training | [Weight files and checkpoints](models.md#saving-weights) |
| Choose a device | [CPU and Vulkan](devices.md) · [Benchmarks](devices.md#performance) · [Limits](devices.md#limits) |
| Coordinate ranks across threads or processes | [Collective communication](dist.md) |

## API reference

- [SMLL](smll/README.md)
- [Vulkan backend](https://github.com/briar-systems/smll-be-vulkan/blob/main/doc/smll_be_vk/README.md)

The reference pages come from Mach documentation comments. Regenerate them with `mach doc .` from the repository root. The guides in this directory are maintained separately.
