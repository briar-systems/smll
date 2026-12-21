# Evaluate Llama perplexity and throughput

Run from the SMLL checkout root with Mach 8.20.0. `--dir` names a Hugging Face Llama directory, such as the ones [the chat demo](../chat/README.md) downloads into `demo/chat/out/data`.

```sh
mach dep pull demo/eval
mach test demo/eval -p debug
mach check demo/eval --all -p debug
mach build demo/eval -p release
mach run demo/eval -p release -- --dir demo/chat/out/data/135M
mach run demo/eval -p release -- --dir demo/chat/out/data/135M --device vulkan
mach run demo/eval -p release -- --dir demo/chat/out/data/135M --device vulkan --json
mach run demo/eval -p release -- --dir demo/chat/out/data/135M --device vulkan --dtype bfloat --json
```

## Flags

- `-d`, `--device <cpu|vulkan>` — execution backend (default `cpu`).
- `-p`, `--dtype <single|half|bfloat>` — weight storage precision (default `single`; computation and KV cache use `B.accumulation(dtype)`).
- `-m`, `--dir <model_dir>` — required Hugging Face Llama directory containing `config.json`, `model.safetensors`, `vocab.json`, and `merges.txt`.
- `-t`, `--text <path>` — optional text file for sliding-window perplexity (defaults to a short built-in validation paragraph).
- `-c`, `--context <n>` — sliding window length (default `512`).
- `-s`, `--stride <n>` — sliding window advance (default `256`; capped to `context - 1` so every target token `1..total-1` has left context).
- `-n`, `--decode <n>` — number of greedy single-token decode steps to time (default `16`).
- `-r`, `--runs <n>` — timed repetitions for prefill and decode after one untimed warm-up; the best run is reported (default `3`).
- `--json` — emit a single JSON object to stdout.

The harness reports sliding-window `perplexity`, `mean_nll`, `scored_tokens`, warm best-of-N prefill and greedy decode throughput, and `peak_live_bytes` / `peak_reserved_bytes` after model load and warmup.
