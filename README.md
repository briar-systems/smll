# SMLL

The simple machine learning library for Mach. Build a model from ordinary Mach records and functions, evaluate it eagerly, and differentiate a scalar loss with a reverse tape. Training and inference run end to end on a CPU or on any Vulkan GPU: values, gradients and optimizer state stay where the tape is placed.

## What it does today

- **Runs published language models.** [The chat demo](demo/chat) holds a conversation with SmolLM2 from its released weights at 135M, 360M or 1.7B parameters. It is a Llama-style model: rotary positions, grouped attention heads, RMS normalization and a gated perceptron. [The GPT-2 demo](demo/gpt2) runs the released 124M weights. Both reproduce PyTorch's logits within 0.0001 and its greedy continuations token for token, on the CPU and on the GPU. The 360M model answers at 52 tokens a second on an RTX 2080 SUPER and 15 on a desktop CPU, and the 1.7B model fits that 8 GB card with its weights kept in the 16 bits they are published in. Each program is a 500 KB executable that links only libc and the Vulkan loader. The model is a library module, `smll.models.llama`, that reads a Hugging Face `config.json` and registers the published parameter names.
- **Fine-tunes them.** [The fine-tune demo](demo/finetune) trains all 135 million parameters of SmolLM2-135M on Tiny Shakespeare. In 1 minute 50 seconds on the same card the loss on held out text falls from 3.65 to 3.11 and the model stops answering like an assistant and starts writing verse. With `--adapt` it freezes the model and trains LoRA adapters instead, which fits the 1.7B model on that 8 GB card, and the 1.8 MB adapter file it saves loads in PyTorch's PEFT and gives the same loss there.
- **Classifies images.** [The ResNet demo](demo/resnet) runs ResNet-18 from the ImageNet weights timm publishes and names what is in a photograph. Its scores agree with PyTorch's within 0.000003 on the CPU and on the GPU. The network is `smll.models.resnet`, which builds ResNet-18, 34, 50 or any other depths and widths under torchvision's parameter names.
- **Transcribes speech.** [The Whisper demo](demo/whisper) runs OpenAI's Whisper tiny from its released weights: it reads a WAV file at any sample rate, tells which of 99 languages is spoken, and writes the speech down or translates it to English, a minute of talk in 2.2 seconds on the GPU. It detects the language and produces every token Hugging Face does on three recordings in two languages. The model is `smll.models.whisper` and the feature extraction is `smll.audio`, whose log-mel features agree with Hugging Face's within 0.0000001.
- **Searches by meaning.** [The embed demo](demo/embed) runs all-MiniLM-L6-v2, the most downloaded sentence encoder, from its released weights and vocabulary, and finds the passage that answers a question that shares no word with it. Its WordPiece tokenizer gave Hugging Face's ids on all 93,000 tokens of a multilingual test, and its vectors agree with PyTorch's within 0.0000004. The encoder is `smll.models.bert`, which loads any BERT-style checkpoint.
- **Draws.** [The diffusion demo](demo/diffusion) trains a U-Net from nothing on MNIST in four minutes on the GPU and then draws the digits it is asked for, none of them a training image, by classifier-free guidance over fifty DDIM strides.
- **Trains real networks on either device.** A convolutional network reaches 98.8% on MNIST in three epochs, a residual network with batch normalization reaches 98.6%, where PyTorch training the same network lands between 98.3% and 98.7%, and a character transformer learns Tiny Shakespeare in 40 seconds on the GPU. Host and GPU losses agree to six digits.
- **Uses any GPU.** The Vulkan backend needs Vulkan 1.1 and no optional feature, so it is tied to no vendor's toolkit. It has only been run on an NVIDIA card so far.
- **Reads and writes PyTorch's weights.** Linear, convolution, embedding, normalization and recurrent layers store their parameters in PyTorch's layouts and gate order, and `safetensors` files move between the two by parameter name. A test loads weights PyTorch initialized and requires the outputs PyTorch computed.
- **Covers the working set.** Linear, embedding, convolution over images with groups and dilation and over sequences, transposed convolution, padded pooling, nearest upsampling, batch, layer, group and RMS normalization, dropout, LSTM, GRU, multi-head attention with padding masks, transformer blocks, parameter freezing and low-rank adapters. SGD, momentum, RMSProp, Adam and AdamW with warmup, step and cosine schedules and gradient clipping. A parallel data loader with reproducible augmentation, byte-level BPE and WordPiece tokenizers, token sampling, WAV files, resampling and log-mel features, checkpoints, and double, single, half, bfloat and int32 storage.
- **Differentiates twice.** Every backward rule is written in differentiable operations, so gradients run on the device and Hessian-vector products work through every layer.
- **Is deterministic.** CPU results are bitwise identical for any thread count, loader batches are identical for any worker count, and an optimizer step that would produce a non-finite value changes nothing.

It is about 22,500 lines of Mach plus 2,200 for the Vulkan backend, with 199 core tests and six Vulkan backend tests. It depends on `mach-std`, `mach-math` for transcendental functions and `mach-json` for safetensors headers.

## Performance

Measured on one idle machine: a Ryzen 7 5800X3D (16 threads) and an RTX 2080 SUPER, against PyTorch 2.16 running the same models with the same sizes. The demos and the two bench programs print the SMLL figures.

| Workload | SMLL, CPU | PyTorch, CPU | SMLL, Vulkan | PyTorch, CUDA |
| --- | --- | --- | --- | --- |
| 1024 by 1024 product, single precision | 4.6 ms | 3.1 ms | 0.56 ms | 0.28 ms |
| 2048 by 2048 product, single precision | 34 ms | 23 ms | 2.8 ms | 2.0 ms |
| MNIST perceptron, one epoch | 1.1 s | 0.74 s | 0.80 s | 0.35 s |
| MNIST convolutional network, one epoch | 10.6 s | 4.9 s | 3.6 s | 0.54 s |
| MNIST residual network, one epoch | 18.7 s | 5.0 s | 6.2 s | 1.9 s |
| MNIST diffusion U-Net, one epoch | 205 s | 47 s | 61 s | 5.0 s |
| Character transformer, one training step | 77 ms | 52 ms | 25 ms | 7.9 ms |
| GPT-2 generation, one token | 25 ms | 35 ms | 11 ms | 6.2 ms |
| ResNet-18, 16 images at 224 by 224 | 400 ms | 130 ms | 58 ms | 8.3 ms |
| MiniLM sentence vectors, 4,892 lines of verse | 14.3 s | 3.6 s | 2.6 s | 0.77 s |
| Whisper tiny, 60 seconds of speech to text | 6.2 s | 2.3 s | 2.2 s | 0.88 s |
| SmolLM2-135M fine-tuning step, 4 by 128 tokens | 3.3 s | 2.0 s | 0.53 s | 0.12 s |
| SmolLM2-135M LoRA step, same tokens | 1.4 s | 0.72 s | 0.27 s | 0.15 s |
| SmolLM2-1.7B LoRA step, 16-bit frozen weights | | | 1.8 s | 0.65 s |

Chat with SmolLM2, in tokens a second, against `generate` in `transformers` 5.27:

| Model | SMLL, CPU | PyTorch, CPU | SMLL, Vulkan | PyTorch, CUDA |
| --- | --- | --- | --- | --- |
| 135M | 38 | 25 | 73 | 42 |
| 360M | 16 | 13 | 52 | 40 |
| 1.7B, 16-bit weights on the GPU | 3.6 | 3.4 | 18 | 39 |

Generating text matches PyTorch or beats it on a CPU and with the smaller models on a GPU. Classifying images with ResNet-18 takes three times as long on a CPU and seven on a GPU, and sentence vectors take four and three and a half. Speech to text takes two and a half times as long on both, and SMLL on the GPU is as fast as PyTorch on the CPU. Training on a CPU takes 1.5 to 2.2 times as long as PyTorch, and 3.7 times for the residual network, whose batch normalizations are many small elementwise passes. Training on a GPU takes two to seven times as long, least for adapters and most for the small convolutional network. Training memory is larger too: a full 135M step takes 6.4 GB of device memory, or 4.5 with gradient checkpointing, where PyTorch takes 2.9, and 1.7B adapters take 5.2 against 5.0. The MNIST figures favour PyTorch slightly, since its data sat preloaded on the device while SMLL's epoch reads, normalizes and uploads every batch through the loader. The gap on a GPU is mostly elementwise work: each activation, normalization and gradient is its own dispatch and its own buffer, where PyTorch fuses or hand-writes them. Features came first, and fusing those passes is the next performance step.

## Coming from PyTorch

A tape plays the part of PyTorch's implicit graph. It owns every intermediate value of one forward and backward pass, and `T.reset` releases them all at once.

| PyTorch | SMLL |
| --- | --- |
| `torch.tensor(values)` | `T.from(?t, dims, rank, values, count, tracked)` |
| `a @ b`, `a + b`, `torch.relu(a)` | `ops.matmul(?t, a, b)`, `ops.add(?t, a, b)`, `ops.relu(?t, a)` |
| `x.transpose`, `x.view`, `x[a:b]` | `T.transpose`, `T.reshape`, `T.slice`, all views without a copy |
| `torch.cat`, `torch.stack`, `x[index]` | `ops.concat`, `ops.stack`, `ops.index_select` |
| `nn.Linear(i, o)` and `layer(x)` | `nn.linear(?m, "name", i, o, 1)` and `nn.forward(?t, layer, x)` |
| `nn.Conv2d`, `nn.MaxPool2d`, `nn.Flatten` | `nn.conv2d` with `nn.convolve`, `vision.max_pool2d`, `vision.flatten` |
| `nn.Linear(bias=False)`, `nn.Conv2d(bias=False)` | the last argument of `nn.linear` and of every convolution, zero for no bias |
| `nn.Conv1d` | `nn.conv1d` with `nn.convolve1d` |
| `nn.Conv2d(groups=, dilation=)` | `nn.grouped_conv2d`, with `gap_y` and `gap_x` of the `vision.Placement` one less than the dilation |
| `nn.ConvTranspose2d` | `nn.conv_transpose2d` with `nn.convolve_transposed` |
| `nn.MaxPool2d(padding=)`, `nn.AvgPool2d(padding=)` | `vision.Window{padding: ...}` |
| `nn.Embedding` | `nn.embedding` with `nn.lookup` |
| `nn.LayerNorm`, `nn.BatchNorm1d`, `nn.BatchNorm2d` | `nn.layernorm` with `nn.standardize`, `nn.batch_norm` with `nn.normalize` |
| `torchvision.models.resnet18()` | `resnet.build(?model, resnet.resnet18(classes))` with `resnet.logits` |
| `nn.RMSNorm`, `F.silu` | `nn.rmsnorm` with `nn.rescale`, `ops.silu` |
| `nn.GroupNorm`, `nn.InstanceNorm2d` | `nn.groupnorm` with `nn.group_normalize`, one group per channel for instance normalization |
| `F.leaky_relu`, `F.elu`, `F.softplus` | `ops.leaky_relu`, `ops.elu`, `ops.softplus` |
| `F.interpolate(scale_factor=, mode="nearest")`, `nn.Upsample` | `vision.upsample2d` |
| `F.gelu(x)`, `F.gelu(x, approximate="tanh")`, `torch.erf` | `ops.gelu_erf`, `ops.gelu`, `ops.erf` |
| `attention_mask` of a padded batch | `nn.padding_bias` with `nn.biased_attention` |
| `transformers.BertModel`, sentence-transformers pooling | `bert.build` with `bert.encode`, `bert.pool`, `bert.embed` |
| `p.requires_grad_(False)` | `nn.freeze(p)`, `nn.freeze_all(?model)`, and `nn.thaw` to undo |
| `peft.LoraConfig`, `get_peft_model` | `nn.lora` with `nn.adapt` for one projection, `llama.adapt` for a language model |
| `nn.LSTM`, `nn.GRU` | `nn.lstm`, `nn.gru` with `nn.unroll` |
| `nn.MultiheadAttention`, `nn.TransformerEncoderLayer` | `nn.multihead` with `nn.attend`, `nn.encoder` with `nn.encode` |
| `F.cross_entropy(logits, targets)` | `nn.nll(?t, nn.log_softmax(?t, logits), targets)` |
| `loss.backward()` | `autograd.backward(?t, loss)` |
| `torch.optim.AdamW(...)`, `opt.step()` | `optim.init(?opt, ?model, optim.adamw(0.01), rate)`, `optim.step(?opt)` |
| `clip_grad_norm_(params, 1.0)` | `opt.clip = optim.Clip.norm{1.0}` |
| Learning rate schedulers | `opt.warmup` and `opt.schedule` |
| `model.eval()` with `torch.no_grad()` | a tape from `T.init(?t, 0)` |
| `.to(device)` | `T.place(?t, ?device)` and `nn.place(?model, ?device, dtype)` |
| `DataLoader`, `transforms` | `loader`, `data`, `transform` |
| `safetensors.torch.save_file`, `load_file` | `safetensors.save`, `safetensors.load` |
| `torch.autograd.functional.hvp` | `autograd.hessian_vector` |
| `torch.utils.checkpoint` | `autograd.checkpoint` |
| `GPT2Tokenizer` and other byte-level BPE tokenizers | `tokenizer.load`, `tokenizer.encode`, `tokenizer.decode` |
| `BertTokenizer` | `wordpiece.load`, `wordpiece.encode`, `wordpiece.sentence`, `wordpiece.decode` |
| `transformers.WhisperForConditionalGeneration`, `generate` | `whisper.build` with `whisper.hear`, `whisper.decode`, `whisper.likeliest`, `whisper.transcribe` |
| `transformers.WhisperFeatureExtractor` | `audio.log_mel` with `audio.whisper` |
| `torchaudio.load`, `torchaudio.functional.resample` | `audio.load`, `audio.resample` |
| `torch.multinomial` after top-k and top-p | `sample.pick` |

Three things work differently on purpose.

1. Nothing is hidden. There is no global graph, no garbage collector and no implicit device. A failed operation returns `nil` and leaves the reason on the tape.
2. A steady training loop allocates nothing after its first step, because a reset tape hands its buffers to the next pass.
3. Parameters are registered by name on a model, and a layer is a record of those parameters with a function that applies it. Writing a new layer needs no base class.

To load a PyTorch model, register the same layers under the names of its `state_dict` and call `safetensors.load`. Linear, convolution, embedding, normalization and GRU parameters load as saved. Three things differ: an LSTM keeps one bias where PyTorch adds `bias_ih` and `bias_hh`, recurrent names carry no `_l0` suffix, and `nn.multihead` keeps separate query, key and value projections where PyTorch packs them into `in_proj_weight`. [The fixture script](fixture/torch/make.py) shows a whole export.

Storage comes in five precisions: `double` (the default), `single`, `half`, `bfloat` and `int32`. Set `t.dtype = backend.DType.single{}` after initializing a tape to allocate new results in single precision. Call `nn.place(?model, ?device, dtype)` before registering layers to choose where and how parameters live. `ops.cast` converts between precisions and is differentiable between real ones.

## Try it

Each demo keeps downloads in its own `out/data/` directory so Mach skips them when copying local dependencies. If you already downloaded weights into a demo's `data/` directory, move it to `out/data/` there before running the demo. The fetch scripts can recreate this cache after cleaning the output directory.

Run from the checkout root with Mach 8.20.0 and the dependencies pinned in each manifest.

```sh
mach dep pull .
mach build .
mach test .

mach dep pull demo/xor
mach build demo/xor
mach run demo/xor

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

- [XOR](demo/xor/src/main.mach) trains a two-layer classifier with tanh, cross-entropy and Adam. It checks that all four correct classes receive more than 99% probability.
- [Regression](demo/regression/src/main.mach) fits `y = 3x - 2` using shuffled mini-batches and SGD. It saves the weights in both formats, reloads each into a newly initialized model and checks the prediction at 4.
- [Diffusion](demo/diffusion/src/main.mach) trains a diffusion model on the MNIST images and draws digits with it. A U-Net of 294,000 parameters, built from strided convolutions, group normalization, upsampling and concatenation, learns to see the image in a noised one, and `--draw 3 1 4` draws those digits from noise with the saved model. [Details and a picture](demo/diffusion/README.md).
- [MNIST](demo/mnist/src/main.mach) trains a two-layer perceptron, a LeNet-style convolutional network (two 5 by 5 convolutions with 16 and 32 filters, each rectified and max-pooled, then a linear layer) or a small residual network from `smll.models.resnet` (four stages of one block each, 16 to 128 filters, batch normalization throughout) with Adam through the parallel loader. It checks that test accuracy passes 97% for the perceptron and 98% for the other two after three epochs. The arguments are `mnist [host|vulkan] [mlp|cnn|resnet] [data directory]`. `fetch.sh` downloads the IDX archives, verifies their SHA-256 sums and decompresses them into `demo/mnist/out/data`. The demo links the Vulkan loader, so on Linux it installs std's thread backend from `mach-posix-threads`, as any program that links a C library and spawns threads must.
- [Shakespeare](demo/shakespeare/src/main.mach) trains a three-block character-level transformer on Tiny Shakespeare with AdamW, warmup, a cosine schedule and gradients clipped to a global norm of one. It checks that the loss falls below 2.0, then samples 500 characters. It takes the same `host` or `vulkan` argument, and `fetch.sh` downloads the corpus.
- [GPT-2](demo/gpt2/src/main.mach) runs the published GPT-2 (124M) weights. `fetch.sh` downloads `model.safetensors` and the tokenizer files, the model is declared under the tensor names of that file and filled by `safetensors.load`, and text goes through the byte-level BPE [tokenizer](src/tokenizer.mach). `mach run demo/gpt2 --profile release -- vulkan` checks three prompts against [values recorded from PyTorch](demo/gpt2/reference.json): identical token ids, next-token logits within 0.01 and an identical 30-token greedy continuation. A third argument is continued as a prompt instead, drawing 120 tokens from the 40 most likely at temperature 0.8. The program caches attention keys and values, so each new token costs one position, and rewinds its tape after every block, so a 900-token prompt needs about 1 GB of device memory.
- [Chat](demo/chat/src/main.mach) holds a conversation with SmolLM2, a Llama-style chat model, from its published weights. `fetch.sh [135M|360M|1.7B]` downloads one size, 360M by default, and the program reads the model's dimensions from its `config.json`, so one program runs all three. With no question it reads turns from standard input and keeps the conversation, with a question it answers once and reports the rate, and `--check` compares five conversations against [values recorded from PyTorch](demo/chat/reference). `--compact` keeps the weights in 16 bits, which the 1.7B model needs on an 8 GB card. See [its README](demo/chat/README.md).
- [Fine-tune](demo/finetune/src/main.mach) trains published SmolLM2 weights on Tiny Shakespeare with AdamW, four windows of 128 tokens a step for 150 steps. It trains every parameter of the 135M model, or with `--adapt` LoRA adapters on a frozen model of any of the three sizes, and `--save` writes the result. It checks that the loss over held out text falls by 0.4 and continues the same prompt before and after. Gradient checkpointing is on unless `--keep` is given: a full step then takes 4.5 GB of device memory and 0.67 seconds on an RTX 2080 SUPER, against 6.4 GB and 0.53 seconds with `--keep`. On the host a step takes 3.3 seconds with `--keep`. See [its README](demo/finetune/README.md).
- [Whisper](demo/whisper/src/main.mach) writes down what is said in a recording with Whisper tiny from its published weights. `fetch.sh` downloads the weights, the tokenizer files and three recordings, the program reads WAV files at any rate, tells the language unless `--language` names it, and prints the text, or its English translation with `--translate`. A recording longer than thirty seconds is heard in windows cut at pauses. `--check` requires the language and every token Hugging Face produces for the three recordings. [Details](demo/whisper/README.md).
- [Embed](demo/embed/src/main.mach) searches text by meaning with all-MiniLM-L6-v2 from its published weights. `fetch.sh` downloads the weights, dimensions and vocabulary, the program turns the 60 passages of `corpus.txt` or the lines of any file into unit vectors and lists the five closest to each query, and `--check` requires Hugging Face's token ids exactly and its vectors and similarities within 0.0001 on 14 sentences chosen to exercise the tokenizer. [Details](demo/embed/README.md).
- [ResNet](demo/resnet/src/main.mach) classifies images with ResNet-18 from the ImageNet weights timm publishes. `fetch.sh` downloads the weights and the class names, the program reads binary PPM images and prints the five likeliest classes of each, and `--check` requires PyTorch's five likeliest classes in PyTorch's order with scores within 0.001 on three images and times a batch of 16. [Details](demo/resnet/README.md).
- [Bench](demo/bench/src/main.mach) times products, elementwise chains, axis reductions and MLP and convolutional training steps on one CPU thread and on many, in single and double precision. It is a local tool: build it with `mach build demo/bench --profile release` and run `out/linux-x86_64/release/bin/bench` from `demo/bench`, with `--threads n`, `--runs n`, `--only text` to select cases by name and `--large` for 2048 products.

## One training step

This fragment uses the model, layers, inputs and labels from the XOR demo. The model and optimizer persist across batches. Create the inputs on the training tape after each reset.

```mach
T.reset(?t);
optim.zero_grad(?model);

val h:      *T.Tensor = ops.tanh(?t, nn.forward(?t, hidden, x));
val logits: *T.Tensor = nn.forward(?t, output, h);
val loss:   *T.Tensor = nn.cross_entropy(?t, logits, ?labels[0], ROWS);
if (loss == nil) { ret 4; }

if (!autograd.backward(?t, loss)) { ret 5; }
if (!optim.step(?opt)) { ret 6; }
```

Pass raw scores to cross-entropy. Apply softmax separately when you need class probabilities.

## Ownership and failure

1. Initialize an `nn.Model`, then register layers and parameters. Create the optimizer after the final registration. Keep the model, optimizer and tapes at stable addresses. Release them in reverse order with `fin`.
2. Use one training tape per forward and backward pass. Its arena owns intermediate values, gradients and operation state. `T.reset` invalidates every tensor and view on that tape but keeps its device buffers, handing them back to requests of the same precision and size class in the next pass, so a steady training loop stops allocating after its first step even when its shapes drift (`t.allocations` counts requests that reached the device). `T.zeros` clears a reused buffer and `T.blank` does not, for a result the caller overwrites completely. Buffers left unused for a whole pass are released. Keep epoch-level data on a separate tape.
3. Fill fresh inputs before using them. Treat shared values as immutable during a pass. Parameter binding borrows storage and keeps gradients local until backward. Updates and loads advance parameter versions. Backward rejects stale bindings.
4. Tensor operations return `nil` on failure. The first reason stays in `t.failure` until reset, and `T.name(t.failure)` spells it for a message. Check a result before reading its fields. After a failed pass, reset the tape and rebuild its inputs.
5. Backward seeds a tracked single-element result with one. Gradients are tensors on the tape's device, read with `T.gradient(x)`, and accumulate across passes until `optim.zero_grad`. To accumulate across mini-batches, clear once and step only after the last backward pass. Backward hands the gradient of each intermediate result, and the intermediates of its own rules, back to the tape as soon as nothing reads them, so a pass needs little more memory than its forward half. Only leaves and bound parameters keep their gradients. Set `t.retain = 1` on a tape to keep them all.
6. An optimizer step proposes every update on the device and checks the proposals for non-finite values before changing anything. A rejected step changes no parameter or optimizer state. With `opt.clip` set the gradient norm is measured and applied in the same pass, and a non-finite norm rejects the step.
7. For inference initialize a tape with `T.init(?t, 0)`. No backward nodes are recorded, dropout returns its input and batch normalization uses its running statistics. Reset the tape between predictions. Within a long prediction, take `T.mark(?t)` once and call `T.rewind(?t, mark, ?x, 1)` after each layer to hand every intermediate but the layer's result back for reuse, which bounds memory by the largest layer. The GPT-2 demo does this for each block.

## Shapes and operators

A scalar has rank zero. Other dimensions are positive, and a tensor has at most 16 axes. Flat indices follow logical row-major order, including transposed and sliced inputs. Views share both values and gradient storage. `T.reshape` works on any view whose layout allows it: axes split freely, and axes that merge must lie back to back in memory. Use `ops.copy` first when they do not.

| Operation | Input | Output |
| --- | --- | --- |
| Elementwise binary | Right-aligned axes of equal size or size one | Broadcast shape |
| Matrix product | `[..., M, K]` and `[..., K, N]` | `[..., M, N]` with broadcast batches |
| Linear layer | `[..., rows, inputs]` | `[..., rows, outputs]` |
| Axis reduction | Any valid axis | Same rank, reduced axis of length one |
| Index select | Any tensor, an axis and an int32 index vector of length `n` | The axis replaced by `n` |
| Scatter add | A base, an axis, `n` int32 indices and `n` source slices | The base shape with slices summed in |
| Take along | Any tensor and int32 indices of its rank, equal except along the axis | The index shape |
| Concatenation | Equal shapes except along one axis | Joined along that axis |
| Stack | Equal shapes | A new axis of length `count` |
| Split and select | Lengths along one axis, or one coordinate | Views sharing values and gradients |
| Embedding lookup | int32 ids of length `n` | `[n, width]` |
| Batch normalization | Features along a chosen axis | Same shape |
| Attention | Queries and keys of equal depth, one value per key | One weighted value per query |
| Convolution | `[N, C, H, W]`, `[F, C / G, KH, KW]` filters in `G` groups and a `vision.Placement` of strides, zero border and gaps between taps | `[N, F, OH, OW]` |
| Transposed convolution | `[N, C, H, W]`, `[C, F / G, KH, KW]` filters and a `vision.Transposition` | `[N, F, OH, OW]`, the image a convolution of that placement would have read |
| Padding | `[N, C, H, W]` and a `vision.Padding` | A zero border on each side |
| Pooling | `[N, C, H, W]` and a `vision.Window` with an optional border and gaps | `[N, C, OH, OW]` from complete windows, as a maximum or a mean |
| Flatten | `[N, ...]` | `[N, features]` |

Every backward rule is written in differentiable operations, so gradients run on the same device as the forward pass and can themselves be differentiated. Index selections with repeated indices sum their gradients through a segmented scatter, with no atomics and a deterministic result. Scatters reject indices outside the target. Gathers trust their indices, since checking them would need a host round trip on every forward pass.

Masks are ordinary real tensors of zeros and ones that never receive gradients. `ops.greater` and `ops.sign` build them from values, and `ops.where` and `ops.masked_fill` blend with them. A zero weight suppresses even infinities and NaNs. Fractional masks interpolate between the two values. `ops.maximum`, `ops.minimum`, `ops.max_axis` and `ops.min_axis` split the gradient evenly between tied operands. `ops.clamp` passes it through the closed interval, and `ops.abs` has zero slope at the origin. `ops.detach` shares values without a gradient edge, and `ops.attach` gives a value computed that way a reverse rule of its own.

## Losses and layers

| Loss | Notes |
| --- | --- |
| `nn.mse`, `nn.l1` | Mean squared and mean absolute residuals |
| `nn.smooth_l1`, `nn.huber` | Quadratic below a threshold and linear above it |
| `nn.bce_with_logits` | Stable for any logit, with the exact slope `sigmoid(x) - z` everywhere |
| `nn.nll` | Log probabilities and int32 targets, picked on the device |
| `nn.cross_entropy` | Raw scores and host labels, uploaded once as int32 indices |

`nn.groupnorm` registers PyTorch's `GroupNorm` scale and shift, and `nn.group_normalize` standardizes each group of channels of each sample over its channels and positions, the same in training and inference. `vision.upsample2d` repeats every pixel over a block of whole factors. `ops.leaky_relu`, `ops.elu` and `ops.softplus` take PyTorch's slopes at zero.

`nn.conv1d` registers `[outputs, inputs, width]` filters over sequences shaped `[batch, channels, length]`, applied by `nn.convolve1d` with a stride and a zero border. `nn.linear` registers `<name>.weight` as `[outputs, inputs]` and `<name>.bias`, and `nn.conv2d` registers `[outputs, inputs, height, width]` filters with a bias, both in PyTorch's names and layouts. The last argument of `nn.linear` and of every convolution says whether the layer has a bias at all, as PyTorch's `bias=` does. `nn.grouped_conv2d` splits the channels into groups, one group per channel being a depthwise convolution, and `nn.conv_transpose2d` registers `[inputs, outputs / groups, height, width]` filters. Both load from a PyTorch `state_dict` as saved. `nn.accuracy(?t, logits, targets)` takes the int32 targets of `nn.nll` and returns one untracked scalar, counting a target tied for the top with k others as 1/(k + 1).

`nn.lstm` and `nn.gru` register recurrent cells with weights shaped `[gates * hidden, inputs]` in PyTorch's gate order. `nn.unroll` runs any `nn.Cell` over a sequence shaped `[time, batch, features]` and records every step. The LSTM forget gate starts open. `nn.multihead` projects queries, keys and values, splits heads through views and accepts a causal flag. `nn.positional` computes sinusoidal codes once and keeps them out of saved weights. `nn.padding_bias` builds the bias that hides the filler of a padded batch and `nn.biased_attention` adds a bias to the scores before the softmax. `nn.layernorm` is layer normalization with a learned scale and shift, and `nn.rmsnorm` divides by the root mean square alone and learns only a scale, as Llama-style models do. `nn.encoder` is a pre-norm transformer block with a GELU perceptron.

`nn.freeze(p)` stops training one parameter and `nn.freeze_all(?model)` a whole model: backward computes no gradient for a frozen parameter, and an optimizer initialized afterwards keeps no state or scratch for it, and freezing discards any pending gradient for that parameter. Changing its training status invalidates tapes that already borrowed it. `nn.thaw` undoes it and leaves buffers alone. Choose what trains before `optim.init`. `nn.lora(?m, name, inputs, outputs, rank, alpha)` registers a low-rank correction for a projection as `<name>.lora_A.weight` and `<name>.lora_B.weight`, on any model, and `nn.adapt(?t, layer, x, y)` adds `alpha / rank` times the correction of input `x` to the projection's output `y`.

## Gradient checkpointing

`autograd.checkpoint(?t, f, context, input)` runs `f` on a tape of its own and keeps only its result. Backward reruns `f` on another temporary tape to recover the gradients, so the intermediates never outlive a run. The function must compute the same values on every run, so leave dropout and batch normalization statistics outside it. Parameters it binds receive their gradients when backward reaches the checkpoint. A graph-recording backward pass such as `autograd.hessian_vector` rejects checkpoints with a configuration error.

For custom activations, provide an `ops.Unary` value function and derivative to `ops.map`. Binary rules use `ops.zip`, which handles broadcasting and gradient accumulation. These callbacks run on the host. On a device that cannot call host code, SMLL copies the operands to the host, applies the rule and copies the result back. For a custom operation with saved state, allocate that state with `T.reserve`, attach a pull rule with `T.record` and add contributions with `ops.accumulate`.

## Optimizers and schedules

`optim.init(?opt, ?model, method, rate)` takes one of these methods. The helpers use the conventional defaults.

| Method | Helper | Rule |
| --- | --- | --- |
| `sgd` | `optim.sgd()`, `optim.momentum(m)` | Gradient descent with optional heavy-ball or Nesterov momentum, dampening and L2 penalty |
| `adam` | `optim.adam()` | Bias-corrected moments with an optional L2 penalty |
| `adamw` | `optim.adamw(decay)` | Adam with decoupled weight decay |
| `rmsprop` | `optim.rmsprop()` | Root mean square scaling with optional momentum |

Set `opt.warmup` for a linear ramp from zero and `opt.schedule` for what follows: `constant`, `steps` (multiply by `gamma` every `every` steps) or `cosine` (a half cosine to `floor` of the base rate over `period` steps, then held at the floor). `optim.rate(?opt)` reports the rate the next step applies.

Set `opt.clip = optim.Clip.norm{limit}` to bound the L2 norm over every gradient of a step, as PyTorch's `clip_grad_norm_` does. Each gradient is scaled by `limit / max(norm, limit)` as its rule reads it, on the device with no readback. Stored gradients are not modified, and parameters without a gradient in the pass are left out.

### Mixed-precision training

Place a model in `half` or `bfloat` before registration. The optimizer keeps an FP32 master weight per trainable parameter and computes its updates, moments and clipping norm in FP32. The model sees the rounded weights. An update that would overflow the model precision rejects the entire step. Freezing and thawing retain the master weight. Loading fresh weights or writing a parameter replaces its base for the next update.

For an FP16 training tape, use a fixed loss scale to protect small derivatives. With `loss` computed on `t` after clearing gradients, the update is

```mach
val LOSS_SCALE: f64 = 1024.0;

if (!autograd.backward_scaled(?t, loss, LOSS_SCALE)) { ret 0; }
if (!optim.step(?opt)) { ret 0; }
```

The tape's local gradients carry the multiplier. Bound parameter gradients are unscaled as they accumulate in FP32, including inside recomputed blocks. Clipping and weight decay use those unscaled values. If scaling overflows, clear gradients and repeat the forward and backward passes with a smaller multiplier. The library does not adjust it automatically.

Training checkpoints preserve the master weights. Standalone weight files contain the values at the model's storage precision. Use the checkpoint format to resume small updates exactly.

## Second derivatives

Use `autograd.hessian_vector(?t, loss, x, direction)` in place of backward on a fresh training graph. The target must be a dense tracked leaf or the local tensor returned by `T.bind`. Give the direction the same shape. The operation computes the Hessian of the scalar loss with respect to that leaf times the direction. It consumes the tape and leaves persistent model gradients untouched.

The first reverse pass records its own backward rules as a graph, and the second differentiates the gradient along the direction. Custom unary rules supply `second` and binary rules supply `aa`, `ab` and `bb`. A missing rule on the differentiated path produces a configuration error.

## Data

A `data.Dataset` is a context and a `fill` callback that writes example `i` as f64 host values into caller buffers, together with the example count, the feature and target shapes and the scratch bytes each call needs. `fill` must be safe to call from several threads at once. Owners keep their record at a stable address and expose the view in its `dataset` field.

| Source | Build | Release |
| --- | --- | --- |
| Host arrays, borrowed | `data.arrays(?a, features, targets, count, layout)` | nothing |
| Index selection over a parent, repeats allowed | `data.subset(?s, ?alloc, parent, indices, n)` | `data.subset_dnit(?s)` |
| Parts of one layout, end to end | `data.concat(?c, ?alloc, parts, n)` | `data.concat_dnit(?c)` |
| IDX features and targets files | `idx.open(?x, images, labels)` | `idx.dnit(?x)` |

IDX files are validated completely before use: the magic prefix, the element type, the rank, every dimension, a file length exactly matching the header and equal example counts. Examples are then read on demand with positioned reads.

A `transform.Transform` derives its output layout from its input and writes each example to a separate buffer. `transform.normalize`, `crop`, `flip` and `one_hot` cover per-channel scaling, padded random crops, horizontal mirroring and one-hot targets. A stage draws randomness only from the stream it receives, and `transform.stream(seed, epoch, position)` derives that stream, so augmentation is reproducible.

`loader.init(?l, ?alloc, dataset, stages, n, options)` starts `options.workers` threads that fill a ring of `options.depth` host staging batches ahead of the consumer. With no workers each batch is prepared on the consumer. Call `loader.begin(?l, epoch)` and then `loader.next(?l, ?t)` until it reports `done`. Each batch is uploaded to the tape's device as dense `[count, features...]` values in the tape precision, with targets as real values or int32 indices. The epoch order and every example's stream depend only on the seed, the epoch and the example's position, so batches are identical for any worker count. A tape failure keeps the batch for a retry after `T.reset`. A dataset failure ends the epoch. `loader.dnit` stops the workers after their current batch, joins them and frees every buffer, at any point of an epoch.

## Text

`tokenizer.load` reads a byte-level BPE vocabulary and merge list in the format GPT-2 publishes, and `tokenizer.encode` and `tokenizer.decode` convert between text and token ids, reproducing the ids Hugging Face produces for every text in the GPT-2 and chat demos' references. `tokenizer.special` makes a token such as `<|im_end|>` encode whole wherever text spells it, and `tokenizer.isolate_digits` cuts every digit into a piece of its own, as SmolLM2's tokenizer does. A vocabulary need not hold every byte: a byte without a token is dropped, as Hugging Face drops it when no unknown token is set.

`wordpiece.load` reads a BERT `vocab.txt`. `wordpiece.encode` cleans text of control characters, lowercases it and strips its accents, cuts it at whitespace, punctuation and ideographs and cuts each word into the longest pieces the vocabulary holds, and `wordpiece.sentence` frames the result with `[CLS]` and `[SEP]` and cuts it to a limit. `wordpiece.keep_case` is for a cased vocabulary. The character tables are read out of the Hugging Face `tokenizers` library itself by the generator, since its own are older than current Unicode, and the result gave the same ids as that library on every line of an 8,408-line multilingual test.

`sample.pick(how, scores, count, ?rng, scratch)` chooses the next token from host scores. A `sample.Settings{temperature, top_k, top_p}` applies its fields in that order, and each reaches greedy choice at its own limit, so the zero record is greedy and a zero `top_p` is too. Start from `sample.tempered(t)` to sample the whole distribution and narrow it from there, or `sample.greedy()`. The caller provides `count` indices of scratch and nothing allocates.

## Image models

`smll.models.resnet` is the residual classifier of torchvision and timm: a 7 by 7 stem, a max pool, four stages of basic or bottleneck blocks with the stride on the 3 by 3 convolution, a mean over the feature map and a linear head.

```mach
val net: *resnet.ResNet = resnet.build(?model, resnet.resnet18(1000));
if (net == nil || !safetensors.load(?model, "model.safetensors")) { ret 0; }

val scores: *T.Tensor = resnet.logits(?tape, net, images);
```

`resnet.resnet18`, `resnet.resnet34` and `resnet.resnet50` give the standard shapes, and a `resnet.Config` written by hand sets the class count, input channels, stem width, the width and depth of each stage and the block kind. `resnet.build` registers every parameter and running statistic under torchvision's name, so published weights load without a mapping. `resnet.features` stops before the head and returns `[batch, features]`, which is what a new head for another task trains on.

On a training tape the network trains like any other. `resnet.freeze_statistics(net, 1)` keeps every batch normalization on its running statistics while it does, the usual way to fine-tune published weights on small batches, and `layer.frozen` does the same for one `nn.BatchNorm`. On an inference tape each block rewinds the tape behind it, so a pass holds one block's intermediates at a time.

## Sentence encoders

`smll.models.bert` is the encoder of BERT, MiniLM and the sentence-embedding models built on them: token, position and segment vectors, then blocks of bidirectional attention and an exact-GELU perceptron, each normalized after it is added to its input.

```mach
var shape: bert.Config;
if (!bert.read(?alloc, "model/config.json", ?shape)) { ret 0; }

val net: *bert.Bert = bert.build(?model, shape);
if (net == nil || !safetensors.load(?model, "model/model.safetensors")) { ret 0; }

val vectors: *T.Tensor = bert.embed(?tape, net, tokens, nil, ?lengths[0], batch, bert.Pooling.mean{});
```

`tokens` is an int32 vector of `batch` sequences back to back, each filled to one length with the padding token, and `lengths` gives how much of each is real. `bert.encode` returns the hidden states `[batch, length, width]`, attention never reading the filler, and `bert.pool` reduces them to one unit vector per sequence: the mean over its own tokens, or the state of its first token with `bert.Pooling.first{}`. The dot product of two vectors is the cosine similarity. The segment argument takes an int32 vector for models that tell a first text from a second, and `nil` puts every token in the first. On a training tape the result carries gradients to every parameter.

## Speech

`smll.audio` turns sound into what a model hears, and `smll.models.whisper` is the Whisper family of speech recognizers: an encoder of two convolutions and attention blocks over log-mel features, and a decoder that attends to its own tokens and to the encoder.

```mach
var sound: audio.Sound;
var heard: audio.Sound;
if (!audio.load(?alloc, "talk.wav", ?sound) || !audio.resample(?sound, audio.WHISPER_RATE, ?heard)) { ret 0; }

val mel: audio.Mel = audio.whisper(shape.mels);
if (!audio.log_mel(mel, heard.samples, heard.count, 2 * shape.frames, features)) { ret 0; }

var dims: [3]usize       = [3]usize{1, shape.mels, 2 * shape.frames};
val h:    *whisper.Heard = whisper.hear(?tape, net, T.from(?tape, ?dims[0], 3, features, dims[1] * dims[2], 0));
if (h == nil || !whisper.transcribe(?work, net, h, ?rules, shape.positions, ?tokens)) { ret 0; }
```

`audio.load` reads a WAV file of integer or floating samples into one channel, averaging the channels of a file with several, and `audio.resample` changes its rate through a windowed sinc filter that removes what the new rate cannot carry. `audio.log_mel` computes the features of Whisper's feature extractor: frames under a Hann window, the power of each frequency gathered into the mel bands `audio.filters` builds, and the logarithm of that held within eight powers of ten of the loudest. It works in double precision, where the path Hugging Face takes when PyTorch is installed works in single and differs from its own double precision path by 0.00003.

`whisper.read` and `whisper.rules` take a model's dimensions and its decoding rules from `config.json`: the tokens every transcription opens with, the ones never said, the ones not said first and the one that ends it. `whisper.build` registers the parameters under Hugging Face's names. `whisper.hear` encodes thirty seconds of features and prepares what each decoder block attends to, `whisper.likeliest` picks the likeliest of some tokens after a prefix, which is how the language is told, and `whisper.transcribe` decodes greedily on a second tape that it resets for every token. `whisper.decode` returns the scores after every position of whole sequences, and on a training tape carries gradients to every parameter of both halves, so the model fine-tunes like any other.

## Language models

`smll.models.llama` is the decoder that Llama, SmolLM2, TinyLlama and their relatives share: RMS normalization, rotary positions, attention whose key and value heads may be fewer than its query heads, a gated SiLU perceptron and a vocabulary projection. A Hugging Face config with `tie_word_embeddings: true` reuses the embedding table. Otherwise the loader requires `lm_head.weight`. For a hand-built `llama.Config`, set `untied` to request a separate head.

```mach
var shape: llama.Config;
if (!llama.read(?alloc, "model/config.json", ?shape)) { ret 0; }

val net: *llama.Llama = llama.build(?model, shape);
if (net == nil || !safetensors.load(?model, "model/model.safetensors")) { ret 0; }
```

`llama.read` takes the dimensions from a Hugging Face `config.json`, and `llama.build` registers every parameter under the name the published `model.safetensors` gives it, so loading needs no mapping. The reader rejects unsupported activations, projection biases, head depths and rotary scaling or interleaving.

There are two ways to run it:

- `llama.logits(?t, net, tokens, batch)` is the whole differentiable pass, `[batch, positions, vocabulary]`, for training and for scoring text. On an inference tape it rewinds after every block. With `net.frugal` set, a training tape recomputes each block during backward instead of keeping its intermediates, which takes a third less device memory in the fine-tune demo and is what fits 1.7B adapters on an 8 GB card.
- A `llama.Session` generates. `llama.open` reserves the keys and values of a number of positions on the device, `llama.feed(?s, ids, count, scores)` takes the conversation so far and computes only the tokens it has not seen, and `llama.restart` forgets it. Each new token costs one position.

A test builds a small model from weights PyTorch initialized and requires `LlamaForCausalLM`'s logits, from the batched pass and from a session fed one token at a time.

`llama.adapt(?extra, net, llama.attention(), rank, alpha)` adds LoRA adapters to the chosen projections of every block, the query and value projections here and all seven with `llama.every()`. The adapters are registered on a model of the caller's under PEFT's names, so after `nn.freeze_all(?base)` an optimizer over `extra` trains them alone and `safetensors.save(?extra, path)` writes a file PEFT loads. A fresh adapter changes nothing, and a second test loads the adapter file PEFT writes and requires the logits PEFT computes.

To write another architecture, register parameters with `nn.parameter` under the names of its weights file, fill fresh ones with `nn.uniform`, and compose `ops` in a forward function. [The module](src/models/llama.mach) is 800 lines with its tests and uses nothing private to the library.

## Saving weights

`safetensors.save` and `safetensors.load` exchange weights by parameter name with other tools. Each tensor keeps its storage precision on save and converts to the parameter's precision on load. A tensor already in that precision moves as bytes and others convert a megabyte-scale stretch at a time through `T.unpack`, so the 3.4 GB of a 1.7B-parameter model reach the GPU in about three seconds once the file is in the page cache. A loading model may register its parameters in any order, and tensors it lacks are ignored. The loader checks each requested tensor’s layout before changing any parameters. Escaped names are decoded before matching. Duplicate keys and the reserved parameter name `__metadata__` are rejected.

`io.save` and `io.load` use a compact versioned format keyed by registration order and shapes. Recreate the same architecture in the same order before loading.

For training, call `io.save_checkpoint` after an optimizer step. Use unique, nonempty parameter names. Recreate the model with the same names, shapes, registration order and precisions. Initialize the same optimizer method over the same parameters, restore any later freeze or thaw choices and call `io.load_checkpoint`. Version 3 rejects older training checkpoints because they lack the information needed to match optimizer slots to parameters. The standalone weight format is unchanged. The checkpoint restores weights, learning rate, step counts, optimizer state and the model random stream. It clears accumulated gradients. Keep the dataset cursor and any independent random streams in your training program. The schedule, warmup and clipping are configuration, set again after `optim.init`.

## Reference

[Browse the generated API reference](doc/smll/README.md). Edit the Mach docstrings in `src/` and regenerate with `mach doc .`. Check the canonical layout with `mach fmt --check .`.

## Devices

CPU execution is built in. The shared `cpu.HOST` device runs every command on the calling thread. `cpu.driver()` opens a CPU device that owns one worker per hardware thread, and `cpu.configured(?config)` chooses the count through `cpu.Config`. Opened devices split large commands over disjoint ranges of their output, so every result is bitwise identical to `cpu.HOST`, and host callbacks may run on several threads at once. Single and double precision products pack their operands into cache-blocked panels for register-tiled kernels, with AVX2 and FMA selected at run time on x86-64. Every output sums its contraction in fixed blocks, so products also match across thread counts. A product with fewer than four rows or columns, such as one token through a layer, skips the packing and reads its operands in place. Fills, copies, rectifiers, arithmetic, sums and maxima over contiguous single and double precision rows run in vector lanes that reproduce the scalar reference bit for bit. On Linux a program that links a C library is loader-hosted and starts no std threads until it installs a host-thread backend, as `demo/mnist` does with `mach-posix-threads`. Without one the device runs every command on the calling thread and `cpu.threads` reports one. Applications choose any number of devices explicitly. The [device interface](doc/smll/backend.md) is shared by the [CPU implementation](src/backend/cpu.mach) and the [Vulkan package](backends/vulkan). The latter is a separate Mach project in this checkout. Only its consumers pull Vulkan bindings and compile shaders.

1. Get a driver and call `driver.enumerate(driver.context)`. Open an adapter with `driver.open(driver.context, index, ?device)`. Keep the resulting device at a stable address.
2. Call `T.place(?t, ?device)` before allocating on a tape, and `nn.place(?model, ?device, dtype)` before registering parameters. The default is the shared CPU device. Reset preserves placement.
3. Check `device.supports` for the operation and precision you need. A rejected kernel records a backend error. Submissions and uploads queue in order and may complete asynchronously. Downloads, host reads and buffer releases wait for the work they depend on. Call `backend.sync(?device)` to wait explicitly.
4. Use `T.transfer(?dst, x, tracked)` to copy logical elements across tapes or devices. Copies within one device stay on that device, including transposed views and precision changes. The copy uses the destination precision and starts a new leaf, so gradients do not cross this boundary. Shared views and parameter bindings stay on their original device.
5. Release all borrowing tapes before calling `backend.close(?device)`. Closing a device with live tapes fails. Serialize calls to each device.

### Vulkan

[Device implementation](backends/vulkan/src/device.mach) · [Shader](backends/vulkan/src/compute.mach) · [Reference](backends/vulkan/doc/smll_be_vk/README.md) · [Demo](demo/vulkan/src/main.mach)

```sh
mach dep pull backends/vulkan
mach build backends/vulkan
mach dep pull demo/vulkan
mach build demo/vulkan
mach run demo/vulkan
```

The Vulkan package requires Vulkan 1.1 and no optional device feature. It stores `single`, `half`, `bfloat` and `int32` tensors. Commands whose operands are all `int32` compute in exact 32-bit integers, and the 16-bit precisions pack two elements per word and compute in `single`. Tensors live in device-local memory, or in mapped memory on devices that share it with the host. Commands, zero fills and uploads are recorded into a ring of frames, each with its own command buffer, descriptor pool, staging range and fence, so a training step queues without host round trips until something is read back. Each frame tracks the buffers it has read and written and places a barrier only where a command depends on an earlier one. Buffers are bound to regions of shared 64 MiB memory blocks, so allocating a tensor rarely reaches the driver, and emptied blocks are kept up to a fixed budget.

Elementwise operations, gathers and scatters use one invocation per output. Products run in a register-blocked kernel that keeps each invocation's outputs in registers and streams operand slabs through shared memory. Reductions and long contractions use one workgroup per output with a shared-memory tree, and split very long inner axes into two passes through a device scratch buffer. The demo checks every mode, every precision, hazard ordering, gradients, host callbacks and a full AdamW training run against the host device. `mach run demo/vulkan --profile release -- bench` times products, small commands and a training step.

To add another backend, implement `backend.Driver` and populate the callbacks on `backend.Device`. A command computes `y = alpha * op(a, b) + beta * y` over a rank-four output space of strided views, as [the reference device](src/backend/cpu.mach) shows for every operation. Each allocation belongs to a tape, which recycles it across resets, clearing it with a `fill` command unless the next result overwrites it whole, and releases it once it goes a whole pass unused or the tape is destroyed. Draw buffer metadata from the allocator passed to `allocate` and return it in `release`. Copy any command metadata needed after dispatch. Order uploads after earlier commands, and complete all queued work before returning from synchronization. The application imports the implementation alongside SMLL.

## Limits

- SiLU, both GELU variants and erf each use one elementwise kernel per direction. First-order backward writes directly into the input gradient. Higher derivatives use differentiable operations. General elementwise fusion is still missing.
- Convolution builds a matrix of every patch before multiplying it, which is memory traffic the size of the input times the filter area. It is why the convolutional rows of the performance table are four to twelve times PyTorch's.
- A training tape keeps every forward value until it is reset, since backward reads them. An inference pass releases them only where the program rewinds. Training therefore takes 1.5 to 2 times PyTorch's memory at the 135M size, and `autograd.checkpoint` trades a second forward pass for most of the difference.
- Pooling has no ceiling mode, no option to leave the border out of an average, and no returned indices. Padding is constant only.
- A weights file is read whole into host memory before its tensors are uploaded.
- CPU products on `half` and `bfloat` storage are several times slower than on `single`. Vulkan computes both at full speed.
- Dropout masks are drawn on the host and uploaded.
- Whisper's decoder runs over every token so far for each new one, without keeping the keys and values of the earlier ones, and decodes greedily without timestamps.
- Sound is read from WAV files only.
- `ops.erf` and `ops.gelu_erf` use an erf approximation with absolute error up to 1.5e-7 before rounding, even for double precision. Their gradients use the analytic derivatives.
- A graph-recording pass such as `autograd.hessian_vector` rejects gradient checkpoints.
- Mixed precision uses explicit tape and model placement. There is no automatic per-operation precision selection or dynamic loss scaling.
- The Vulkan backend stores no `double`, and one device runs one command stream at a time.

