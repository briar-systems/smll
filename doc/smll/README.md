# smll

Version 0.1.0.

| Artifact | Kind | Entry |
| :--- | :--- | :--- |
| `smll` | `static` | `smll.lib.smll` |

| Directory | |
| :--- | :--- |
| [`backend/`](backend/README.md) | typed device interface |
| [`lib/`](lib/README.md) |  |

| Module | |
| :--- | :--- |
| [`autograd`](autograd.md) | reverse-mode differentiation over a recorded tape, with Hessian-vector products by differentiating backward again |
| [`backend`](backend.md) | typed device interface |
| [`data`](data.md) | index batches and differentiable row selection |
| [`io`](io.md) | versioned little-endian model weights and training checkpoints |
| [`kernel`](kernel.md) | maps tensor layouts onto backend commands |
| [`nn`](nn.md) | model parameters, layers and differentiable losses |
| [`ops`](ops.md) | eager differentiable operations |
| [`optim`](optim.md) | parameter updates, learning rate schedules and gradient clearing on the model's device |
| [`safetensors`](safetensors.md) | model parameters in the safetensors format, keyed by parameter name |
| [`tensor`](tensor.md) | tensor storage, zero-copy views, host access and operation recording |
| [`vision`](vision.md) | valid spatial windows on images shaped [batch, channels, height, width] |

Depends on `std`, `math`, `json`.
