# Whisper

Write down what is said in a recording with Whisper tiny, from the weights OpenAI publishes. The program reads a WAV file, brings it to 16 kHz, turns it into the log-mel features the model hears, tells which language is spoken and decodes the text.

```sh
./demo/whisper/fetch.sh
mach dep pull demo/whisper
mach build demo/whisper --profile release
mach run demo/whisper --profile release -- vulkan
mach run demo/whisper --profile release -- vulkan talk.wav interview.wav
mach run demo/whisper --profile release -- vulkan --translate demo/whisper/out/data/japanese-audio.wav
mach run demo/whisper --profile release -- vulkan --check
```

The first argument is `host` or `vulkan`, and every other one is a recording. With none it transcribes the eleven seconds of `out/data/jfk.wav`, a 44.1 kHz stereo file:

```
running on the first Vulkan device
demo/whisper/out/data/jfk.wav <|en|>
 And so my fellow Americans ask not what your country can do for you ask what you can do for your country.
--- 11 seconds of sound in 339ms
```

| Flag | Meaning |
| --- | --- |
| `--language code` | Language spoken, as `en` or `ja`. Without it the model tells which of its 99 languages it hears |
| `--translate` | Write the speech down in English whatever language it is in |
| `--check` | Compare against the values recorded from Hugging Face instead of transcribing |

A recording is any WAV file of 8, 16, 24 or 32-bit integer samples or 32 or 64-bit floating ones, at any rate and with any number of channels. Other formats convert with `ffmpeg -i talk.mp3 talk.wav`.

## What the model needs

The model is `smll.models.whisper` in the library and the sound handling is `smll.data.audio`. Together they are:

- `audio.load` and `audio.resample`: a WAV file as one channel of samples, and a windowed sinc filter that brings it to 16 kHz.
- `audio.log_mel`: 25 ms frames every 10 ms under a Hann window, the power of each frequency gathered into 80 mel bands, and the logarithm of that. The spectra are two matrix products on the host.
- An encoder of two convolutions over the features (`nn.conv1d`), the second halving the frame rate, fixed sinusoidal positions and four blocks of attention, each read through its normalization.
- A decoder of four blocks that attend to the tokens so far and to the encoder, with an output projection tied to the token vectors.
- `whisper.likeliest`, which picks the likeliest of the language tokens after the start token, and `whisper.transcribe`, which decodes greedily under the model's lists of tokens that are never said and not said first.
- The byte-level BPE vocabulary of `smll.text.tokenizer`, which turns the tokens back into text.

A recording longer than thirty seconds is heard in windows. Each window ends at the quietest fortieth of a second of its last five seconds, so that a cut falls in a pause and not inside a word.

## Checking against Hugging Face

`--check` hears the first thirty seconds of the three recordings `fetch.sh` downloads and fails unless:

- the language detected is the one Hugging Face detects: English, English and Japanese,
- every token is the one `WhisperForConditionalGeneration.generate` produces, 164 in all,
- for the recording that is already at 16 kHz, 24 features agree with `WhisperFeatureExtractor` within 0.00001 and 24 encoder states within 0.0005.

The largest differences are 0.00000006 in a feature and 0.000013 in an encoder state. The other two recordings are at 44.1 kHz in stereo and at 48 kHz, and the reference resamples them with scipy's polyphase filter, a different filter from the one here, and the tokens still agree.

| | SMLL, CPU | PyTorch, CPU | SMLL, Vulkan | PyTorch, CUDA |
| --- | --- | --- | --- | --- |
| 60 seconds of speech, 206 tokens | 6.2 s | 2.3 s | 2.2 s | 0.88 s |

Measured on a Ryzen 7 5800X3D and an RTX 2080 SUPER. The decoder here runs over every token so far for each new one, where PyTorch keeps the keys and values of the earlier ones.

`python demo/whisper/reference.py` regenerates `reference.json` from `out/data`. It needs `torch`, `transformers` and `scipy` and uses no network.

- `fetch.sh` downloads `config.json`, `generation_config.json`, `vocab.json`, `merges.txt`, `added_tokens.json` and `model.safetensors` (151 MB) from `openai/whisper-tiny` at a pinned revision, and three recordings from `Xenova/transformers.js-docs`, into `out/data`. It verifies each sha256 and skips a file that is already valid. Only `reference.py` reads `generation_config.json`.

## Other sizes

`whisper.read` and `whisper.rules` take the dimensions and the decoding rules from any Whisper `config.json`, so the base, small, medium and large checkpoints load the same way, and `audio.whisper(128)` is the framing of the large-v3 models. The demo's paths point at one folder, so another size means putting its files there.

## Limits

- Decoding is greedy, without the temperature fallback and the repetition checks the reference implementations use on hard audio.
- Windows are cut at pauses, not at the timestamps the model can predict, and no timestamps are written.
- Whisper tiny is the smallest of the family and mishears accordingly. `things stay civil` comes out as `things taste civil` here and in PyTorch alike.
