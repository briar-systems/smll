[smll](../README.md) / **nn**

# smll.nn

model parameters, layers and differentiable losses. keep the model alive until all borrowing tapes finish

The directory's root module is [`smll.nn`](../nn.md).

| Module | |
| :--- | :--- |
| [`cache`](cache.md) | the keys and values an attention has already computed, kept by position so that a new position costs one pass over itself |
| [`sample`](sample.md) | choosing the next token from host-side scores |
| [`vision`](vision.md) | padding, convolution, transposed convolution and pooling on images shaped [batch, channels, height, width] |

