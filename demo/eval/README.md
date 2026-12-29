# Evaluate Llama perplexity and throughput

Run from the SMLL checkout root with Mach 8.23.0 or newer. `--dir` names a Hugging Face Llama directory, such as the ones [the chat demo](../chat/README.md) downloads into `demo/chat/out/data`.

```sh
mach dep pull demo/eval
mach test demo/eval -p debug
mach check demo/eval --all -p debug
mach build demo/eval -p release
mach run demo/eval -p release -- --dir demo/chat/out/data/135M
mach run demo/eval -p release -- --dir demo/chat/out/data/135M --device vulkan
mach run demo/eval -p release -- --dir demo/chat/out/data/135M --device vulkan --json
mach run demo/eval -p release -- --dir demo/chat/out/data/135M --device vulkan --dtype bfloat --json
mach run demo/eval -p release -- --dir demo/chat/out/data/135M --device vulkan --dtype bfloat --pack int4
mach run demo/eval -p release -- --dir demo/chat/out/data/135M --device vulkan --dtype bfloat --narrow
mach run demo/eval -p release -- --dir demo/chat/out/data/135M --dtype bfloat --kv int8
```

Running `--device vulkan --kv int8` requires `smll-be-vulkan` `0.19.0` or newer (satisfied by the checked-in `0.20.0` pin) on a device with 8-bit storage buffer support; earlier pins support `--kv single`, `half`, and `bfloat` on Vulkan.

## Flags

- `-d`, `--device <cpu|vulkan>` — execution backend (default `cpu`).
- `-p`, `--dtype <single|half|bfloat>` — weight storage precision (default `single`; computation uses `B.accumulation(dtype)`).
- `-k`, `--kv <single|half|bfloat|int8>` — KV cache precision for `llama.Session` evaluation (default `single`; cannot be combined with `--together`; `--device vulkan --kv int8` requires `smll-be-vulkan` `0.19.0` or newer, satisfied by the checked-in `0.20.0` pin, on a device with 8-bit storage buffer support).
- `-m`, `--dir <model_dir>` — required Hugging Face Llama directory containing `config.json`, `model.safetensors`, `vocab.json`, and `merges.txt`.
- `-t`, `--text <path>` — optional text file for sliding-window perplexity (defaults to a short built-in validation paragraph).
- `-c`, `--context <n>` — sliding window length (default `512`).
- `-s`, `--stride <n>` — sliding window advance (default `256`; capped to `context - 1` so every target token `1..total-1` has left context).
- `-n`, `--decode <n>` — number of greedy single-token decode steps to time (default `16`).
- `-r`, `--runs <n>` — timed repetitions for prefill and decode after one untimed warm-up; the best run is reported (default `3`).
- `-w`, `--narrow` — multiply in the 16 bits of the weights, for the perplexity and the times. Needs `--dtype half` or `bfloat`. With `--pack` the packed weights stay as they are, and what they multiply is rounded. `products` in the report names the precision.
- `-q`, `--pack <int8|int4|int4-min>` — pack the projections of every block, and report how far the logits moved from the dense model's.
- `-b`, `--together <n>` — also time the decode steps of `n` sequences at once through `llama_batch`, reported as `together_tok_s` over all of them. Sequence `i` starts at token `i` of the prompt, so no two are alike or of one length. Cannot be combined with `--kv`.
- `--json` — emit a single JSON object to stdout.

With `--pack` the dense model is loaded on the device first and scores up to 128 tokens with native products. It is then packed, timed as `pack_ms` with the device synchronized on both sides, and released. The packed model scores the same tokens (through a `llama.Session` when `--kv` is also given), and `logit_rms_error` and `logit_max_error` compare every score against that native dense baseline. With `--kv` alone (without `--pack`), the harness compares a `llama.Session` in the requested cache precision against the dense `llama.logits` pass using the same autocast setting, isolating KV quantization or cache-cast error. All logit comparisons happen before the warm-up and the timed runs, and outside the memory peaks.

When `--kv` is passed explicitly, perplexity runs token-by-token through `llama.Session` (`O(N)` decode steps per window instead of one `llama.logits` pass, reported as `perplexity_path: "session"`), so large `--text` files take noticeably longer to score than omitting `--kv` (`perplexity_path: "dense"`). When comparing `peak_live_bytes` for a quantized or narrower KV cache, compare against `--kv single` rather than omitting `--kv`, because the default path runs perplexity through `llama.logits` instead of a session.

`weight_bytes` counts what the weights take on the device, with the scales and padding of packed ones. `kv` reports the cache precision name, `kv_bytes` reports `llama.state_bytes` for the throughput session capacity (`prefill_tokens + decode_tokens`), and `perplexity_path` reports which path scored perplexity (`"dense"` when `--kv` is omitted, `"session"` when `--kv` is passed explicitly). `threads` is the number of CPU threads in use.

The harness reports sliding-window `perplexity`, `mean_nll`, `scored_tokens`, warm best-of-N prefill and greedy decode throughput, and `peak_live_bytes` / `peak_reserved_bytes` after model load and warmup.
