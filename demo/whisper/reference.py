# record what Hugging Face computes for the first thirty seconds of each recording fetch.sh downloads: the
# language it detects, the tokens it transcribes, and for a recording already at 16 kHz some of the features and
# encoder states, for the demo's --check
#
# usage: python demo/whisper/reference.py
import json
import pathlib
import wave

import numpy
import torch
from scipy.signal import resample_poly
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "out" / "data"
RATE, SPOTS = 16000, 24
FILES = ("ted_60_16k.wav", "jfk.wav", "japanese-audio.wav")

torch.manual_seed(0)
model = WhisperForConditionalGeneration.from_pretrained(DATA).eval()
extractor = WhisperFeatureExtractor(feature_size=model.config.num_mel_bins)
tokenizer = WhisperTokenizer(str(DATA / "vocab.json"), str(DATA / "merges.txt"))
added = json.loads((DATA / "added_tokens.json").read_text())
names = {v: k for k, v in added.items()}
stop = model.config.eos_token_id


def read(path):
    # 16-bit samples, channels averaged, resampled to 16 kHz by scipy's polyphase filter when recorded otherwise
    with wave.open(str(path), "rb") as f:
        assert f.getsampwidth() == 2
        rate, channels = f.getframerate(), f.getnchannels()
        sound = numpy.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(numpy.float64) / 32768.0
    sound = sound.reshape(-1, channels).mean(axis=1)
    if rate != RATE:
        sound = resample_poly(sound, RATE, rate)
    return sound.astype(numpy.float32), rate == RATE


recordings = []
for name in FILES:
    sound, exact = read(DATA / name)
    window = numpy.zeros(extractor.n_samples, dtype=numpy.float32)
    count = min(len(sound), extractor.n_samples)
    window[:count] = sound[:count]

    # the extractor's double precision path, as fixture/torch/audio.py takes it
    features = torch.from_numpy(extractor._np_extract_fbank_features(window[None], "cpu")).float()
    with torch.no_grad():
        states = model.model.encoder(features).last_hidden_state[0]
        said = model.generate(input_features=features, task="transcribe", return_timestamps=False, do_sample=False,
                              num_beams=1)[0].tolist()

        language = names[model.detect_language(input_features=features)[0].item()]

    ids = [t for t in said if t < stop]
    entry = {"file": name, "exact": exact, "language": language, "ids": ids, "text": tokenizer.decode(ids)}

    if exact:
        g = torch.Generator().manual_seed(1)
        bands = torch.randint(0, features.shape[1], (SPOTS,), generator=g).tolist()
        frames = torch.randint(0, features.shape[2], (SPOTS,), generator=g).tolist()
        places = torch.randint(0, states.shape[0], (SPOTS,), generator=g).tolist()
        columns = torch.randint(0, states.shape[1], (SPOTS,), generator=g).tolist()
        entry["features"] = [[b, f, features[0, b, f].item()] for b, f in zip(bands, frames)]
        entry["states"] = [[p, c, states[p, c].item()] for p, c in zip(places, columns)]
    recordings.append(entry)
    print(name, language, len(ids), repr(entry["text"]))

lines = ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in recordings)
(HERE / "reference.json").write_text('{"recordings": [\n' + lines + "\n]}\n")
