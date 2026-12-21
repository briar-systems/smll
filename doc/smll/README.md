# smll

Version 0.1.0.

| Artifact | Kind | Entry |
| :--- | :--- | :--- |
| `product` | `module` | [`smll.backend.vulkan.product`](backend/vulkan/product.md) |
| `smll` | `static` | `smll.lib.smll` |

| Directory | |
| :--- | :--- |
| [`backend/`](backend/README.md) |  |
| [`lib/`](lib/README.md) |  |

| Module | |
| :--- | :--- |
| [`data`](data.md) | index batches and differentiable row selection |
| [`io`](io.md) | versioned little-endian model weights |
| [`nn`](nn.md) | model parameters, dense layers and differentiable losses |
| [`ops`](ops.md) | eager differentiable operations |
| [`optim`](optim.md) | parameter updates and gradient clearing |
| [`tensor`](tensor.md) | tensor storage, zero-copy views and reverse-mode differentiation |
| [`vision`](vision.md) | valid spatial windows on images shaped [batch, channels, height, width] |

Depends on `std`, `math`, `vk`.
