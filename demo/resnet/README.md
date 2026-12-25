# ResNet

Image classification with ResNet-18 from the weights timm publishes for ImageNet (`timm/resnet18.a1_in1k`, 11.7 million parameters, 1000 classes). The network is `smll.models.resnet` in the library, which registers torchvision's parameter names, so the published `model.safetensors` loads as it is.

```sh
./demo/resnet/fetch.sh
mach dep pull demo/resnet
mach build demo/resnet --profile release
magick photo.jpg photo.ppm
mach run demo/resnet --profile release -- vulkan photo.ppm
mach run demo/resnet --profile release -- vulkan --check
mach run demo/resnet --profile release -- vulkan --profile
```

The first argument is `host` or `vulkan`, and every other one is an image. For each it prints the five likeliest classes:

```
cats.ppm, 640 by 480
  48.4%  tabby
  34.9%  Egyptian cat
  6.4%  tiger cat
  0.8%  mouse
  0.6%  lynx
```

That is the photograph of two cats on a couch from the COCO validation set, and PyTorch with timm's own preprocessing lists the same five classes in the same order, at 52.1%, 28.4%, 8.6%, 1.3% and 0.6%. The percentages differ because the two resize differently, not because the networks do.

Images are binary PPM files, which any image tool writes, so the program needs no image decoder. It scales an image until its shorter side is 256 pixels, each result pixel being the mean of the source pixels it covers, takes the middle 224 by 224, and removes ImageNet's mean and deviation from each color.

## Checking against PyTorch

`--check` builds three synthetic images, the same ones `reference.py` gave PyTorch, and fails unless the five likeliest classes of each are PyTorch's in PyTorch's order with scores within 0.001. The inputs are identical to the last bit, so this compares the networks alone. It does this twice, for the network as it was loaded and with every batch normalization folded into the convolution before it by `resnet.fold`, which is how the demo classifies images. The largest score difference on either device is 0.000003. After each comparison it times a batch of 16 images. `--profile` prints where the GPU time of such a batch goes, by stage and operation, for both forms of the network.

| | SMLL, CPU | PyTorch, CPU | SMLL, Vulkan | PyTorch, CUDA |
| --- | --- | --- | --- | --- |
| 16 images | 266 ms | 130 ms | 26 ms | 8.3 ms |

Measured on a Ryzen 7 5800X3D and an RTX 2080 SUPER with the network as it was loaded. PyTorch's convolutions are cuDNN's and MKL's. SMLL's are a kernel over its matrix product's register tiles on the CPU, and kernels of their own on Vulkan.

`python demo/resnet/reference.py` regenerates `reference.json` from `out/data/model.safetensors`. It needs `torch`, `timm` and `safetensors` and uses no network.

- `fetch.sh` downloads `model.safetensors` (47 MB) from `timm/resnet18.a1_in1k` and the class names from `huggingface/label-files`, both at pinned revisions, into `out/data`. It verifies each sha256 and skips a file that is already valid.

## Other depths

`resnet.resnet18`, `resnet.resnet34` and `resnet.resnet50` give the standard shapes, and a `resnet.Config` written by hand builds any widths, depths and class count with basic or bottleneck blocks. Weights torchvision or timm publish for those shapes load the same way. To fine-tune one on small batches call `resnet.freeze_statistics(net, 1)`, which keeps every batch normalization on its published running statistics while the filters, scales and shifts train.
