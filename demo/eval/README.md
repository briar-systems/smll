# Evaluate Llama parity, perplexity, and throughput

Run from the SMLL checkout root with Mach 8.20.0. Without `--dir`, the harness runs the built-in PyTorch fixture (`fixture/torch/llama.safetensors` and `fixture/torch/llama_expect.safetensors`) with no downloads required.

```sh
mach dep pull demo/eval
mach test demo/eval -p debug
mach check demo/eval --all -p debug
mach build demo/eval -p release
mach run demo/eval -p release
mach run demo/eval -p release -- --device vulkan
mach run demo/eval -p release -- --device vulkan --json
mach run demo/eval -p release -- --device vulkan --dtype bfloat --json
```

## Flags

- `-d`, `--device <cpu|vulkan>` — execution backend (default `cpu`).
- `-p`, `--dtype <single|half|bfloat>` — weight storage precision (default `single`; computation and KV cache use `B.accumulation(dtype)`).
- `-m`, `--dir <model_dir>` — optional Hugging Face Llama directory containing `config.json`, `model.safetensors`, `vocab.json`, and `merges.txt`. When omitted, fixture mode runs.
- `-t`, `--text <path>` — optional text file for sliding-window perplexity in `--dir` mode (defaults to a short built-in validation paragraph).
- `-c`, `--context <n>` — sliding window length (default `7` for fixture mode, `512` for `--dir`).
- `-s`, `--stride <n>` — sliding window advance (default `4` for fixture mode, `256` for `--dir`; capped to `context - 1` so every target token `1..total-1` has left context).
- `-n`, `--decode <n>` — number of greedy single-token decode steps to time (default `16`).
- `-r`, `--runs <n>` — timed repetitions for prefill and decode after one untimed warm-up; the best run is reported (default `3`).
- `--tol <f64>` — maximum absolute error tolerance for fixture parity (default `0.001` for `single`, `0.05` for `half`, `0.15` for `bfloat`).
- `--json` — emit a single JSON object to stdout.

In fixture mode, the harness reports `parity` (`max_abs`, `mean_abs`, `rmse`, `non_finite`, `tol`, `passed`) and exits nonzero if any compared value is non-finite or `max_abs > tol`. Because `fixture/torch/llama_expect.safetensors` is computed from `float32` weights, the `half` (`0.05`) and `bfloat` (`0.15`) defaults bound 16-bit weight-rounding error against the `float32` reference rather than matched 16-bit PyTorch reference logits (tracked separately under #4 / #13). Both modes report sliding-window `perplexity`, `mean_nll`, `scored_tokens`, warm best-of-N prefill and greedy decode throughput, and `peak_live_bytes` / `peak_reserved_bytes` after model load and warmup.
