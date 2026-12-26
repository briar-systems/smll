# Train a tiny language model

Run from the SMLL checkout root with Mach 8.24.10 or newer. The corpus is four lines of text in [main.mach](src/main.mach). No downloads or GPU are required.

```sh
mach dep pull .
mach dep pull demo/llm
mach build demo/llm -p release
mach run demo/llm -p release
```

The demo learns a byte-level vocabulary and trains a two-layer Llama model with four query heads sharing two key and value heads. It intentionally memorizes the verse. The reported loss measures training fit.

The program writes `vocab.json`, `merges.txt`, `model.smll` and `model.safetensors` under `out/llm/`. It reloads each model into a fresh set of parameters, compares logits against the trained model, checks a cached prefix plus suffix and generates greedily from the first two tokens.

Change `CORPUS` to try another verse. Keep at least three tokens after encoding. Increase `TARGET` for a larger vocabulary or `STEPS` for more training.
