# Fine-tune

Training that starts from published weights. The program loads SmolLM2-135M, a chat model, trains every one of its 135 million parameters on Tiny Shakespeare for 150 steps, and continues the same prompt before and after. The model comes from `smll.models.llama`, the module the chat demo runs, and nothing about it is specific to this text.

```sh
./demo/chat/fetch.sh 135M
./demo/shakespeare/fetch.sh
mach dep pull demo/finetune
mach build demo/finetune --profile release
mach run demo/finetune --profile release -- vulkan
```

The first argument is `host` or `vulkan`. A second one is the number of steps, 150 by default.

The last twentieth of the text is never trained on. The run fails unless the loss over the same 4096 held out tokens falls by 0.4, and a shorter run than the default only has to improve it. On an RTX 2080 SUPER the default run takes 1 minute 50 seconds and the loss falls from 3.65 to 3.11:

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

The host and the device compute the same thing: the loss before training agrees to seven digits. The host takes about 24 seconds a step on a Ryzen 7 5800X3D where the device takes 0.7, so `host 2` is a reasonable check there.

## What a step is

- Four windows of 128 tokens chosen at random from the training part, each predicting its next token.
- `llama.logits` on a training tape, `nn.cross_entropy`, `autograd.backward`.
- AdamW at a rate of 0.00002 with 10 steps of warmup, a cosine schedule and the gradient norm clipped to 1.

The model is built with `frugal` set, which recomputes each of its thirty blocks during the backward pass instead of keeping all of their intermediate values. A step then needs about 5.2 GB of device memory. Without it the same step does not fit in 8 GB.

Text is continued through a `llama.Session`, the cached decoder the chat demo uses, sampled at temperature 0.8 from the 40 most likely tokens with a fixed seed.
