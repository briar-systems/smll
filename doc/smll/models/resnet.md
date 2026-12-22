[smll](../README.md) / [models](README.md) / **resnet**

# smll.models.resnet

residual image classifiers in torchvision's structure: a strided stem, four stages of residual blocks, a mean
over each channel and a linear classifier, under the parameter names torchvision and timm publish, so
safetensors.load fills them

Source: [`src/models/resnet.mach`](../../../src/models/resnet.mach)

Uses types from [`smll.nn`](../nn.md), [`smll.tensor`](../tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Config`](#config) | `rec` | the shape of a network |
| [`Unit`](#unit) | `rec` | a bias-free convolution and the batch normalization after it |
| [`Block`](#block) | `rec` | one residual block |
| [`ResNet`](#resnet) | `rec` | a network registered on an nn.Model, which owns it |

| Functions | |
| :--- | :--- |
| [`resnet18`](#resnet18) | ResNet-18 for images of three channels |
| [`resnet34`](#resnet34) | ResNet-34 for images of three channels |
| [`resnet50`](#resnet50) | ResNet-50 for images of three channels |
| [`valid`](#valid) | whether a shape describes a network this module can build |
| [`build`](#build) | register a network under the parameter names of a torchvision checkpoint: conv1.weight, bn1.running_mean, layer1.0.conv1.weight, layer2.0.downsample.0.weight, fc.weight and so on |
| [`freeze_statistics`](#freeze_statistics) | choose whether every normalization of a network keeps its running statistics while it trains |
| [`fold`](#fold) | fold every normalization of a network into the convolution before it, which makes inference faster and training fail |
| [`features`](#features) | the mean of every channel after the last block, the vector a classifier or another head reads |
| [`logits`](#logits) | class scores of a batch of images |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `STAGES` | `usize` | `4` | stages of blocks, each after the first halving the image and widening the channels |

## Types

### Config

```mach
pub rec Config {
    classes:    usize;
    channels:   usize;
    stem:       usize;
    widths:     [STAGES]usize;
    depths:     [STAGES]usize;
    bottleneck: u1;
}
```

the shape of a network

| Field | Type | |
| :--- | :--- | :--- |
| `classes` | `usize` | outputs of the classifier |
| `channels` | `usize` | channels of the input images |
| `stem` | `usize` | channels after the first convolution |
| `widths` | `[STAGES]usize` | channels of the middle convolutions of each stage |
| `depths` | `[STAGES]usize` | blocks in each stage |
| `bottleneck` | `u1` | whether a block is a 1 by 1, a 3 by 3 and a 1 by 1 convolution leaving four times its width, as in ResNet-50 and deeper, instead of two 3 by 3 convolutions |

### Unit

```mach
pub rec Unit {
    conv: *smll.nn.Conv2d;
    norm: *smll.nn.BatchNorm;
}
```

a bias-free convolution and the batch normalization after it

| Field | Type | |
| :--- | :--- | :--- |
| `conv` | `*smll.nn.Conv2d` | convolution, nil for a shortcut that passes its input through |
| `norm` | `*smll.nn.BatchNorm` | normalization over the channel axis |

### Block

```mach
pub rec Block {
    first:    Unit;
    second:   Unit;
    third:    Unit;
    shortcut: Unit;
}
```

one residual block

| Field | Type | |
| :--- | :--- | :--- |
| `first` | `Unit` | first convolution, which strides in a block of two |
| `second` | `Unit` | second convolution, which strides in a bottleneck |
| `third` | `Unit` | third convolution of a bottleneck, absent otherwise |
| `shortcut` | `Unit` | projection of the input when the block changes its shape, absent when the input is added as it is |

### ResNet

```mach
pub rec ResNet {
    config:   Config;
    stem:     Unit;
    blocks:   *Block;
    count:    usize;
    features: usize;
    head:     *smll.nn.Linear;
}
```

a network registered on an nn.Model, which owns it

| Field | Type | |
| :--- | :--- | :--- |
| `config` | `Config` | shape |
| `stem` | `Unit` | first convolution |
| `blocks` | `*Block` | every block in order |
| `count` | `usize` | number of blocks |
| `features` | `usize` | channels of the pooled features the classifier reads |
| `head` | `*smll.nn.Linear` | classifier |

## Functions

### resnet18

```mach
pub fun resnet18(classes: usize) Config
```

ResNet-18 for images of three channels

| Parameter | |
| :--- | :--- |
| `classes` | outputs of the classifier, 1000 for ImageNet weights |
| **returns** | shape |

### resnet34

```mach
pub fun resnet34(classes: usize) Config
```

ResNet-34 for images of three channels

| Parameter | |
| :--- | :--- |
| `classes` | outputs of the classifier |
| **returns** | shape |

### resnet50

```mach
pub fun resnet50(classes: usize) Config
```

ResNet-50 for images of three channels

| Parameter | |
| :--- | :--- |
| `classes` | outputs of the classifier |
| **returns** | shape |

### valid

```mach
pub fun valid(c: Config) u1
```

whether a shape describes a network this module can build

| Parameter | |
| :--- | :--- |
| `c` | shape |
| **returns** | one when every count is positive |

### build

```mach
pub fun build(m: *smll.nn.Model, c: Config) *ResNet
```

register a network under the parameter names of a torchvision checkpoint: conv1.weight, bn1.running_mean,
layer1.0.conv1.weight, layer2.0.downsample.0.weight, fc.weight and so on. safetensors.load then fills it from the
model.safetensors timm publishes, ignoring the num_batches_tracked counters that file also holds

| Parameter | |
| :--- | :--- |
| `m` | initialized model, placed where the parameters should live |
| `c` | shape valid accepts |
| **returns** | network owned by m, or nil with a configuration error on m's memory tape when the shape is refused |

### freeze_statistics

```mach
pub fun freeze_statistics(r: *ResNet, frozen: u1)
```

choose whether every normalization of a network keeps its running statistics while it trains. frozen is the
usual way to fine-tune pretrained weights on small batches: the statistics stay the published ones, and the scales,
shifts and filters still learn

| Parameter | |
| :--- | :--- |
| `r` | network |
| `frozen` | one to normalize by the running statistics on training tapes and leave them unchanged |

### fold

```mach
pub fun fold(r: *ResNet) u1
```

fold every normalization of a network into the convolution before it, which makes inference faster and training fail.
call it once the weights are loaded

| Parameter | |
| :--- | :--- |
| `r` | network |
| **returns** | one on success, or zero with the error on the memory of its model. the pairs before the one that failed stay folded, and the network still computes what it did |

### features

```mach
pub fun features(t: *smll.tensor.Tape, r: *ResNet, images: *smll.tensor.Tensor) *smll.tensor.Tensor
```

the mean of every channel after the last block, the vector a classifier or another head reads

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result. on a training tape the batch statistics normalize and the running ones update |
| `r` | network |
| `images` | images shaped [batch, channels, height, width], large enough to survive five halvings |
| **returns** | features shaped [batch, r.features], or nil on failure |

### logits

```mach
pub fun logits(t: *smll.tensor.Tape, r: *ResNet, images: *smll.tensor.Tensor) *smll.tensor.Tensor
```

class scores of a batch of images

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `r` | network |
| `images` | images shaped [batch, channels, height, width] |
| **returns** | scores shaped [batch, classes], or nil on failure |

