# Demos and setup

[SMLL](../README.md) · [API reference](smll/README.md)

## Try it

Each demo keeps downloads in its own `out/data/` directory so Mach skips them when copying local dependencies. If you already downloaded weights into a demo's `data/` directory, move it to `out/data/` there before running the demo. The fetch scripts can recreate this cache after cleaning the output directory.

Run from the checkout root with Mach 8.24.10 or newer and the dependencies pinned in each manifest.

```sh
mach dep pull .
mach build .
mach test .

mach dep pull demo/xor
mach build demo/xor
mach run demo/xor

mach dep pull demo/dist
mach build demo/dist
mach run demo/dist

mach dep pull demo/llm
mach build demo/llm -p release
mach run demo/llm -p release

mach dep pull demo/regression
mach build demo/regression
mach run demo/regression

demo/mnist/fetch.sh
mach dep pull demo/mnist
mach build demo/mnist --profile release
mach run demo/mnist --profile release -- vulkan cnn

mach dep pull demo/diffusion
mach build demo/diffusion --profile release
mach run demo/diffusion --profile release -- vulkan
mach run demo/diffusion --profile release -- vulkan --draw 3 1 4 1 5 9

demo/gpt2/fetch.sh
mach dep pull demo/gpt2
mach build demo/gpt2 --profile release
mach run demo/gpt2 --profile release -- vulkan "The meaning of life is"

demo/chat/fetch.sh
mach dep pull demo/chat
mach build demo/chat --profile release
mach run demo/chat --profile release -- vulkan

demo/whisper/fetch.sh
mach dep pull demo/whisper
mach build demo/whisper --profile release
mach run demo/whisper --profile release -- vulkan

demo/embed/fetch.sh
mach dep pull demo/embed
mach build demo/embed --profile release
mach run demo/embed --profile release -- vulkan "how do plants make food"

demo/resnet/fetch.sh
mach dep pull demo/resnet
mach build demo/resnet --profile release
mach run demo/resnet --profile release -- vulkan --check

demo/chat/fetch.sh 135M
demo/shakespeare/fetch.sh
mach dep pull demo/finetune
mach build demo/finetune --profile release
mach run demo/finetune --profile release -- vulkan
mach run demo/finetune --profile release -- vulkan --adapt
```

The demos use local path dependencies. Repeat their dependency pulls after editing the library to refresh the copied sources.

- [XOR](../demo/xor/src/main.mach) trains a two-layer classifier with tanh, cross-entropy and Adam. It checks that all four correct classes receive more than 99% probability.
- [Dist](../demo/dist/src/main.mach) runs two CPU threads through a shared `smll.dist.rendezvous` to exercise `all_reduce` (`sum`, `mean`, `min`, `max`), `all_gather`, `reduce_scatter` (`sum`), `broadcast` (`root = 1`), and a row-parallel linear layer verified against single-rank `nn.forward`, then tears down cleanly.
- [Tiny Llama](../demo/llm) learns a byte-pair vocabulary, trains a two-layer model on a short verse, compares predictions after both weight reloads, then generates with a KV cache.
- [Regression](../demo/regression/src/main.mach) fits `y = 3x - 2` using shuffled mini-batches and SGD. It saves the weights in both formats, reloads each into a newly initialized model and checks the prediction at 4.
- [Diffusion](../demo/diffusion/src/main.mach) trains a diffusion model on the MNIST images and draws digits with it. A U-Net of 294,000 parameters, built from strided convolutions, group normalization, upsampling and concatenation, learns to see the image in a noised one, and `--draw 3 1 4` draws those digits from noise with the saved model. [Details and a picture](../demo/diffusion/README.md).
- [MNIST](../demo/mnist/src/main.mach) trains a two-layer perceptron, a LeNet-style convolutional network (two 5 by 5 convolutions with 16 and 32 filters, each rectified and max-pooled, then a linear layer) or a small residual network from `smll.models.resnet` (four stages of one block each, 16 to 128 filters, batch normalization throughout) with Adam through the parallel loader. It checks that test accuracy passes 97% for the perceptron and 98% for the other two after three epochs. The arguments are `mnist [host|vulkan] [mlp|cnn|resnet] [data directory]`. `fetch.sh` downloads the IDX archives, verifies their SHA-256 sums and decompresses them into `demo/mnist/out/data`. The demo links the Vulkan loader, so on Linux it installs std's thread backend from `mach-posix-threads`, as any program that links a C library and spawns threads must.
- [Shakespeare](../demo/shakespeare/src/main.mach) trains a three-block character-level transformer on Tiny Shakespeare with AdamW, warmup, a cosine schedule and gradients clipped to a global norm of one. It checks that the loss falls below 2.0, then samples 500 characters. It takes the same `host` or `vulkan` argument, and `fetch.sh` downloads the corpus.
- [GPT-2](../demo/gpt2/src/main.mach) runs the published GPT-2 (124M) weights. `fetch.sh` downloads `model.safetensors` and the tokenizer files, the model is declared under the tensor names of that file and filled by `safetensors.load`, and text goes through the byte-level BPE [tokenizer](../src/text/tokenizer.mach). `mach run demo/gpt2 --profile release -- vulkan` checks three prompts against [values recorded from PyTorch](../demo/gpt2/reference.json): identical token ids, next-token logits within 0.01 and an identical 30-token greedy continuation. A third argument is continued as a prompt instead, drawing 120 tokens from the 40 most likely at temperature 0.8. The program caches attention keys and values, so each new token costs one position, and rewinds its tape after every block, so a 900-token prompt needs about 1 GB of device memory.
- [Chat](../demo/chat/src/main.mach) holds a conversation with SmolLM2, a Llama-style chat model, from its published weights. `fetch.sh [135M|360M|1.7B]` downloads one size, 360M by default, and the program reads the model's dimensions from its `config.json`, so one program runs all three. With no question it reads turns from standard input and keeps the conversation, with a question it answers once and reports the rate, and `--check` compares five conversations against [values recorded from PyTorch](../demo/chat/reference). `--compact` keeps the weights in 16 bits, which the dense 1.7B model needs on an 8 GB card, and `--pack int8|int4|int4-min` packs its projections. See [its README](../demo/chat/README.md).
- [Fine-tune](../demo/finetune/src/main.mach) trains published SmolLM2 weights on Tiny Shakespeare with AdamW, four windows of 128 tokens a step for 150 steps. It trains every parameter of the 135M model, or with `--adapt` LoRA adapters on a frozen model of any of the three sizes, and `--save` writes the result. It checks that the loss over held out text falls by 0.4 and continues the same prompt before and after. Gradient checkpointing is on unless `--keep` is given: a full step then takes 4.5 GB of device memory and 0.67 seconds on an RTX 2080 SUPER, against 6.4 GB and 0.53 seconds with `--keep`. On the host a step takes 3.3 seconds with `--keep`. See [its README](../demo/finetune/README.md).
- [Whisper](../demo/whisper/src/main.mach) writes down what is said in a recording with Whisper tiny from its published weights. `fetch.sh` downloads the weights, the tokenizer files and three recordings, the program reads WAV files at any rate, tells the language unless `--language` names it, and prints the text, or its English translation with `--translate`. A recording longer than thirty seconds is heard in windows cut at pauses. `--check` requires the language and every token Hugging Face produces for the three recordings. [Details](../demo/whisper/README.md).
- [Embed](../demo/embed/src/main.mach) searches text by meaning with all-MiniLM-L6-v2 from its published weights. `fetch.sh` downloads the weights, dimensions and vocabulary, the program turns the 60 passages of `corpus.txt` or the lines of any file into unit vectors and lists the five closest to each query, and `--check` requires Hugging Face's token ids exactly and its vectors and similarities within 0.0001 on 14 sentences chosen to exercise the tokenizer. [Details](../demo/embed/README.md).
- [ResNet](../demo/resnet/src/main.mach) classifies images with ResNet-18 from the ImageNet weights timm publishes. `fetch.sh` downloads the weights and the class names, the program reads binary PPM images and prints the five likeliest classes of each, and `--check` requires PyTorch's five likeliest classes in PyTorch's order with scores within 0.001 on three images and times a batch of 16. [Details](../demo/resnet/README.md).
- [Bench](../demo/bench/src/main.mach) times products, elementwise chains, axis reductions and MLP and convolutional training steps on one CPU thread and on many, in single and double precision. It is a local tool: build it with `mach build demo/bench --profile release` and run `out/linux-x86_64/release/bin/bench` from `demo/bench`, with `--threads n`, `--runs n`, `--only text` to select cases by name and `--large` for 2048 products.
- [Compare](../demo/compare/src/main.mach) runs the same products and training steps in SMLL and, through [compare.py](../demo/compare/compare.py), in PyTorch. Both compute their inputs and weights from one formula, and the script reports a time only where both results agree. No other demo needs PyTorch. See [the commands and results](devices.md#against-pytorch).

## Reference results

These results come from earlier runs of the demos. See [devices and performance](devices.md#performance) for hardware and benchmark details.

- **Runs published language models.** [The chat demo](../demo/chat) holds a conversation with SmolLM2 from its released weights at 135M, 360M or 1.7B parameters. It is a Llama-style model: rotary positions, grouped attention heads, RMS normalization and a gated perceptron. [The GPT-2 demo](../demo/gpt2) runs the released 124M weights. Both reproduce PyTorch's logits within 0.0001 and its greedy continuations token for token, on the CPU and on the GPU. The 360M model answers at 52 tokens a second on an RTX 2080 SUPER and 15 on a desktop CPU, and the 1.7B model fits that 8 GB card with its weights kept in the 16 bits they are published in. Each program is a 500 KB executable that links only libc and the Vulkan loader. The model is a library module, `smll.models.llama`, that reads a Hugging Face `config.json` and registers the published parameter names.
- **Fine-tunes them.** [The fine-tune demo](../demo/finetune) trains all 135 million parameters of SmolLM2-135M on Tiny Shakespeare. In 1 minute 50 seconds on the same card the loss on held out text falls from 3.65 to 3.11 and the model stops answering like an assistant and starts writing verse. With `--adapt` it freezes the model and trains LoRA adapters instead, which fits the 1.7B model on that 8 GB card, and the 1.8 MB adapter file it saves loads in PyTorch's PEFT and gives the same loss there.
- **Classifies images.** [The ResNet demo](../demo/resnet) runs ResNet-18 from the ImageNet weights timm publishes and names what is in a photograph. Its scores agree with PyTorch's within 0.000003 on the CPU and on the GPU. The network is `smll.models.resnet`, which builds ResNet-18, 34, 50 or any other depths and widths under torchvision's parameter names.
- **Transcribes speech.** [The Whisper demo](../demo/whisper) runs OpenAI's Whisper tiny from its released weights: it reads a WAV file at any sample rate, tells which of 99 languages is spoken, and writes the speech down or translates it to English, a minute of talk in 2.2 seconds on the GPU. It detects the language and produces every token Hugging Face does on three recordings in two languages. The model is `smll.models.whisper` and the feature extraction is `smll.data.audio`, whose log-mel features agree with Hugging Face's within 0.0000001.
- **Searches by meaning.** [The embed demo](../demo/embed) runs all-MiniLM-L6-v2, a sentence encoder, from its released weights and vocabulary, and finds the passage that answers a question that shares no word with it. Its WordPiece tokenizer gave Hugging Face's ids on all 93,000 tokens of a multilingual test, and its vectors agree with PyTorch's within 0.0000004. The encoder is `smll.models.bert`, which loads any BERT-style checkpoint.
- **Draws.** [The diffusion demo](../demo/diffusion) trains a U-Net from nothing on MNIST in four minutes on the GPU and then draws the digits it is asked for, none of them a training image, by classifier-free guidance over fifty DDIM strides.
- **Trains real networks on either device.** A convolutional network reaches 98.8% on MNIST in three epochs, a residual network with batch normalization reaches 98.6%, where PyTorch training the same network lands between 98.3% and 98.7%, and a character transformer learns Tiny Shakespeare in 40 seconds on the GPU. Host and GPU losses agree to six digits.
- **Runs Vulkan compute.** The Vulkan backend needs Vulkan 1.1 and no optional feature, so it is tied to no vendor's toolkit. It has only been run on an NVIDIA card so far.
- **Reads and writes PyTorch's weights.** Linear, convolution, embedding, normalization and recurrent layers store their parameters in PyTorch's layouts and gate order, and `safetensors` files move between the two by parameter name.
- **Covers the working set.** Linear, embedding, convolution over images with groups and dilation and over sequences, transposed convolution, padded pooling, nearest upsampling, batch, layer, group and RMS normalization, dropout, LSTM, GRU, multi-head attention with padding masks, transformer blocks, parameter freezing and low-rank adapters. SGD, momentum, RMSProp, Adam and AdamW with warmup, step and cosine schedules and gradient clipping. A parallel data loader with reproducible augmentation, byte-level BPE and WordPiece tokenizers, token sampling, WAV files, resampling and log-mel features, checkpoints, and double, single, half, bfloat and int32 storage.
- **Differentiates twice.** Graph-recording backward passes support Hessian-vector products through differentiable layers. Activation checkpoints require first-order backward.
- **Is deterministic.** CPU results are bitwise identical for any thread count, loader batches are identical for any worker count, and an optimizer step that would produce a non-finite value changes nothing.

SMLL depends on `mach-std`, `mach-math` for transcendental functions and `mach-json` for safetensors headers.
