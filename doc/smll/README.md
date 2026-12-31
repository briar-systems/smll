# smll

Version 0.25.0.

| Artifact | Kind | Entry |
| :--- | :--- | :--- |
| `smll` | `static` | [`smll.lib.smll`](lib/smll.md) |

| Directory | |
| :--- | :--- |
| [`backend/`](backend/README.md) | typed device interface |
| [`data/`](data/README.md) | datasets as indexed example sources, their views, index batches and differentiable row selection |
| [`dist/`](dist/README.md) | synchronous collective, gradient synchronization, consensus optimizer step, and directed point-to-point communication contract over device-resident tensors |
| [`format/`](format/README.md) |  |
| [`lib/`](lib/README.md) |  |
| [`models/`](models/README.md) |  |
| [`nn/`](nn/README.md) | model parameters, layers and differentiable losses |
| [`text/`](text/README.md) |  |

| Module | |
| :--- | :--- |
| [`autograd`](autograd.md) | reverse-mode differentiation over a recorded tape, with Hessian-vector products by differentiating backward again |
| [`backend`](backend.md) | typed device interface |
| [`data`](data.md) | datasets as indexed example sources, their views, index batches and differentiable row selection |
| [`dist`](dist.md) | synchronous collective, gradient synchronization, consensus optimizer step, and directed point-to-point communication contract over device-resident tensors |
| [`kernel`](kernel.md) | maps tensor layouts onto backend commands |
| [`nn`](nn.md) | model parameters, layers and differentiable losses |
| [`ops`](ops.md) | eager differentiable operations |
| [`optim`](optim.md) | parameter updates, learning rate schedules and gradient clearing on the model's device |
| [`quant`](quant.md) | symmetric weight-only quantization for inference on a separate or shared device |
| [`tensor`](tensor.md) | tensor storage, zero-copy views, host access and operation recording |

Depends on `std`, `math`, `json`.
