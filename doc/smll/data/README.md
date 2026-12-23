[smll](../README.md) / **data**

# smll.data

datasets as indexed example sources, their views, index batches and differentiable row selection. keep the epoch tape alive while iterating batches

The directory's root module is [`smll.data`](../data.md).

| Module | |
| :--- | :--- |
| [`audio`](audio.md) | sound for models that listen: WAV files, resampling, and the log-mel features Whisper models read |
| [`idx`](idx.md) | IDX files, the big-endian tensor format of MNIST and Fashion-MNIST, read as datasets with positioned reads |
| [`loader`](loader.md) | shuffled mini-batches assembled by worker threads ahead of one consumer |
| [`transform`](transform.md) | per-example transforms composed into pipelines |

