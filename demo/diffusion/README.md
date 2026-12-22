# Diffusion

Train a diffusion model from nothing and have it draw the digits you ask for. A U-Net of 294,000 parameters learns from MNIST to see the image inside a noised one, and a picture is drawn by starting from pure noise, seeing an image in it, noising that a little less, and seeing again.

```sh
./demo/mnist/fetch.sh
mach dep pull demo/diffusion
mach build demo/diffusion --profile release
mach run demo/diffusion --profile release -- vulkan
mach run demo/diffusion --profile release -- vulkan --draw 3 1 4 1 5 9
```

The first argument is `host` or `vulkan`. Training takes four minutes on an RTX 2080 SUPER and fourteen on a Ryzen 7 5800X3D, then the program draws every digit six times into `out/digits.pgm`:

![sixty digits drawn by the model, every digit from 0 to 9 six times](digits.png)

None of these is a training image. Each starts as different noise, so each row is another hand.

| Flag | Meaning |
| --- | --- |
| `--epochs count` | Passes over the 60,000 training images, 4 by default |
| `--draw` | Draw with the model the last training saved in `out/diffusion.safetensors` instead of training |
| `digit ...` | The digits to draw, in order. Without any, every digit six times |

```
running on the first Vulkan device
epoch 1   loss 0.14680134132504463   1m2s
epoch 2   loss 0.13456612639129162   1m0s
epoch 3   loss 0.1299630142748356   1m1s
epoch 4   loss 0.13205466233193874   1m1s
drew 60 digits in 1.5s to out/digits.pgm
```

The picture is a binary PGM, which most image viewers open and `magick out/digits.pgm digits.png` converts.

## How it works

- **Noising.** A thousand steps add noise to an image until nothing of it is left. Step `t` of an image `x` is `sqrt(kept[t]) x + sqrt(1 - kept[t]) noise`, where `kept` falls from one to nearly zero.
- **Training.** Every image of a batch is noised to a step drawn at random, and the network is given the noised image, the step and the image's label and asked for the clean image, under a mean squared error. One label in ten is hidden, so the network also learns what digits look like in general.
- **Drawing.** Fifty strides walk back through the thousand steps. At each the network sees an image in the current picture twice, with the label and without, and the picture follows the label twice as strongly as the difference between the two says, which is classifier-free guidance. The image seen is then noised to the earlier step with the noise it left unexplained, which is the deterministic sampler of DDIM.

The network is a U-Net: a convolution at full size, a block at half size and two at a quarter, then back up, each size on the way up also reading what the same size saw on the way down. A block is two convolutions, each after a group normalization and a SiLU, with the step and the label added between them as one value per channel. The step enters as 64 sines and cosines.

Everything it is built from is in the library: `nn.conv2d` with a stride for the halvings, `nn.groupnorm`, `ops.silu`, `vision.upsample2d`, `ops.concat` for the paths across, `nn.linear`, `nn.mse` and Adam. The noise is drawn on the host and the rest runs on the device.

Predicting the clean image instead of the noise is what makes four minutes enough: the network learns the outline of a digit first and its strokes after, where a network asked for the noise learns them the other way round and draws strokes without shapes for its first many epochs.

## Speed

| | SMLL, CPU | PyTorch, CPU | SMLL, Vulkan | PyTorch, CUDA |
| --- | --- | --- | --- | --- |
| One epoch, 469 steps of 128 images | 205 s | 47 s | 61 s | 5.0 s |

Measured on a Ryzen 7 5800X3D and an RTX 2080 SUPER with the same network in PyTorch. The gap is convolution, which built a matrix of every patch an image holds before multiplying it when these were measured. It is a command of its own on both devices now, which more than halves an epoch on Vulkan. The host and the GPU reach the same loss to eight digits after an epoch, 0.14680134.
