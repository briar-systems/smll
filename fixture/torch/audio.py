# the log-mel features Hugging Face's WhisperFeatureExtractor computes from a synthetic sound, in double precision,
# for the test in src/audio.mach
#
# usage: python fixture/torch/audio.py
import pathlib

import numpy
import torch
from safetensors.torch import save_file
from transformers import WhisperFeatureExtractor

HERE = pathlib.Path(__file__).resolve().parent
RATE, BANDS, COUNT, SHORT = 16000, 80, 17000, 11000

# the sound the test builds: a tone, a rising chirp and a quiet stretch, longer than the one second the extractor
# is told to read
i = numpy.arange(COUNT, dtype=numpy.float64)
sound = 0.5 * numpy.sin(0.17 * i) + 0.3 * numpy.sin(0.00002 * i * i)
sound[4000:6000] *= 0.001
sound = sound.astype(numpy.float32)

extractor = WhisperFeatureExtractor(feature_size=BANDS, sampling_rate=RATE, hop_length=160, chunk_length=1, n_fft=400)

# all of the second, and the start of it followed by silence
whole = sound[:extractor.n_samples]
start = numpy.zeros(extractor.n_samples, dtype=numpy.float32)
start[:SHORT] = sound[:SHORT]

# the extractor's numpy path, which computes in double precision. its torch path, taken when torch is installed,
# computes in single and agrees with this one to about 0.00003
full, short = (torch.from_numpy(extractor._np_extract_fbank_features(x[None], "cpu")[0]).float() for x in (whole, start))
single = extractor(sound, sampling_rate=RATE, return_tensors="pt").input_features[0]
print("single precision path differs by", (single - full).abs().max().item())

save_file({"full": full.contiguous(), "short": short.contiguous()}, str(HERE / "audio_expect.safetensors"))
print(tuple(full.shape), full.dtype, full.min().item(), full.max().item(), (full - short).abs().max().item())
