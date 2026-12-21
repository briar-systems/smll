# Fine-tune

Training that starts from published weights. The program loads a SmolLM2 chat model, trains it on Tiny Shakespeare for 150 steps, and continues the same prompt before and after. It trains either every parameter or, with `--adapt`, low-rank adapters on a frozen model. The model comes from `smll.models.llama`, the module the chat demo runs, and nothing about it is specific to this text.

```sh
./demo/chat/fetch.sh 135M
./demo/shakespeare/fetch.sh
mach dep pull demo/finetune
mach build demo/finetune --profile release
mach run demo/finetune --profile release -- vulkan
mach run demo/finetune --profile release -- vulkan --adapt
```

The first argument is `host` or `vulkan`.

| Flag | Meaning |
| --- | --- |
| `--model 135M\|360M\|1.7B` | Which size fetched by `demo/chat/fetch.sh` to train, 135M by default |
| `--steps count` | Optimizer steps, 150 by default |
| `--adapt` | Freeze the model and train rank 8 adapters on its query and value projections |
| `--compact` | With `--adapt`, keep the frozen weights in the 16 bits they are published in |
| `--keep` | Keep every block's intermediate values for the backward pass instead of recomputing them: faster, more memory |
| `--save path` | Write what was trained to a `safetensors` file |

The last twentieth of the text is never trained on. The run fails unless the loss over the same 4096 held out tokens falls by 0.4, and a shorter run than the default only has to improve it.

## Every parameter

On an RTX 2080 SUPER the default run trains all 135 million parameters in 1 minute 50 seconds, and the held out loss falls from 3.65 to 3.11:

```
--- before
ROMEO:
I can help identify and mitigate potential risks associated with your work, ensuring a smooth and enjoyable work experience.

--- after
ROMEO:
I shall do anything to save my master's life.

HENRY:
My good master, I will make some noise here,
To show you, and weep for your shame.
```

The host and the device compute the same thing: the loss before training agrees to seven digits. A step takes 0.67 seconds on the device. On a Ryzen 7 5800X3D it takes 6.2 seconds, or 3.3 with `--keep`, so `host --keep --steps 10` is a reasonable check there.

A step is four windows of 128 tokens chosen at random from the training part, each predicting its next token: `llama.logits` on a training tape, `nn.cross_entropy`, `autograd.backward`, then AdamW at a rate of 0.00002 with 10 steps of warmup, a cosine schedule and the gradient norm clipped to 1.

## Adapters

`--adapt` is LoRA. `nn.freeze_all` freezes the model, so backward computes no gradient for its weights and the optimizer keeps no state for them, and `llama.adapt` registers two small matrices beside the query and value projections of every block on a model of their own. Only those train, at a rate of 0.001.

| Model | Trained values | Step on an RTX 2080 SUPER | Device memory | With `--keep` | Held out loss |
| --- | --- | --- | --- | --- | --- |
| 135M | 460,800 of 135 million | 0.44 s | 1.9 GB | 0.27 s, 3.5 GB | 3.65 to 3.23 in 150 steps |
| 360M | 819,200 of 362 million | 0.70 s | 2.9 GB | 0.40 s, 5.7 GB | 3.23 to 3.07 in 20 steps |
| 1.7B with `--compact` | 1,572,864 of 1.7 billion | 1.8 s | 5.2 GB | does not fit | 2.73 to 2.49 in 20 steps |

The 1.7B model does not fit an 8 GB card in single precision, with or without training. Its frozen weights stay in the 16 bits they are published in while the adapters and every activation are single precision.

```
--- after
ROMEO:
You cannot tell the truth,
When the truth is not what you say;
You can't tell the truth but what you say;
But if you can't tell the truth, you cannot be a man.
```

`--adapt --save adapter_model.safetensors` writes the adapters alone, 1.8 MB for the 135M model, under the names PEFT uses. PyTorch loads the file with `set_peft_model_state_dict` on a `LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])` model and computes the same held out loss, 3.22506 against 3.22507 here.

## Memory

A training tape keeps every forward value until it is reset, because backward reads them. By default the program sets the model's `frugal` flag instead, which runs each block under `autograd.checkpoint`: the block's intermediates are dropped after the forward pass and recomputed when backward reaches it. That costs a second forward pass and saves a third or more of the memory. `--keep` turns it off.

| Run | Checkpointed | With `--keep` |
| --- | --- | --- |
| Every parameter of 135M | 4.5 GB, 0.67 s a step | 6.4 GB, 0.53 s a step |
| Adapters on 135M | 1.9 GB, 0.44 s | 3.5 GB, 0.27 s |

Either way backward hands back each gradient and each rule's intermediates as soon as nothing reads them.

Text is continued through a `llama.Session`, the cached decoder the chat demo uses, sampled at temperature 0.8 from the 40 most likely tokens with a fixed seed.
