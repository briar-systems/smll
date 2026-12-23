[smll](../README.md) / [data](README.md) / **audio**

# smll.data.audio

sound for models that listen: WAV files, resampling, and the log-mel features Whisper models read

Source: [`src/data/audio.mach`](../../../src/data/audio.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Sound`](#sound) | `rec` | sound as one channel of samples |
| [`Mel`](#mel) | `rec` | how sound is cut into features |

| Functions | |
| :--- | :--- |
| [`whisper`](#whisper) | the framing of a Whisper model |
| [`release`](#release) | free the samples of a sound |
| [`decode`](#decode) | read a WAV file held in memory: integer samples of 8, 16, 24 or 32 bits or floating ones of 32 or 64, with several channels averaged into one |
| [`load`](#load) | read a WAV file |
| [`resample`](#resample) | the same sound at another rate, through a windowed sinc filter that removes what the new rate cannot carry |
| [`valid`](#valid) | whether a framing can be computed |
| [`filters`](#filters) | the triangular filters that gather a spectrum into mel bands, evenly spaced on Slaney's scale from zero to half the rate, each scaled to unit area, as librosa and Hugging Face build them |
| [`log_mel`](#log_mel) | the log-mel features of a sound, as Whisper's feature extractor computes them: frames centered every hop samples under a Hann window, the power of each frequency gathered into mel bands, the logarithm of that held within eight powers of ten of the loudest and scaled to lie near plus and minus one |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `WHISPER_RATE` | `usize` | `16000` | the framing every Whisper model was trained on |
| `WHISPER_WINDOW` | `usize` | `400` |  |
| `WHISPER_HOP` | `usize` | `160` |  |

## Types

### Sound

```mach
pub rec Sound {
    a:       *std.allocator.Allocator;
    samples: *f64;
    count:   usize;
    rate:    usize;
}
```

sound as one channel of samples

| Field | Type | |
| :--- | :--- | :--- |
| `a` | `*std.allocator.Allocator` | allocator the samples came from |
| `samples` | `*f64` | count samples, each between minus one and one |
| `count` | `usize` | number of samples |
| `rate` | `usize` | samples per second |

### Mel

```mach
pub rec Mel {
    rate:   usize;
    window: usize;
    hop:    usize;
    bands:  usize;
}
```

how sound is cut into features

| Field | Type | |
| :--- | :--- | :--- |
| `rate` | `usize` | samples per second the sound must have |
| `window` | `usize` | samples each frame reads, even |
| `hop` | `usize` | samples between the starts of frames |
| `bands` | `usize` | mel bands per frame |

## Functions

### whisper

```mach
pub fun whisper(bands: usize) Mel
```

the framing of a Whisper model

| Parameter | |
| :--- | :--- |
| `bands` | mel bands the model reads, num_mel_bins of its config: 80, or 128 for the large-v3 models |
| **returns** | framing at 16 kHz with 25 ms windows every 10 ms |

### release

```mach
pub fun release(s: *Sound)
```

free the samples of a sound

| Parameter | |
| :--- | :--- |
| `s` | sound that decode, load or resample filled |

### decode

```mach
pub fun decode(a: *std.allocator.Allocator, bytes: Bytes, out: *Sound) u1
```

read a WAV file held in memory: integer samples of 8, 16, 24 or 32 bits or floating ones of 32 or 64, with
several channels averaged into one

| Parameter | |
| :--- | :--- |
| `a` | allocator for the samples |
| `bytes` | the file |
| `out` | uninitialized destination, released with release |
| **returns** | one on success, zero with nothing held when the bytes are not such a file |

### load

```mach
pub fun load(a: *std.allocator.Allocator, path: Path, out: *Sound) u1
```

read a WAV file

| Parameter | |
| :--- | :--- |
| `a` | allocator for the file, released before returning, and for the samples |
| `path` | file to read |
| `out` | uninitialized destination, released with release |
| **returns** | one on success, zero with nothing held when the file is unreadable or not a WAV file decode accepts |

### resample

```mach
pub fun resample(s: *Sound, rate: usize, out: *Sound) u1
```

the same sound at another rate, through a windowed sinc filter that removes what the new rate cannot carry

| Parameter | |
| :--- | :--- |
| `s` | sound to read |
| `rate` | positive samples per second of the result |
| `out` | uninitialized destination with s's allocator, released with release |
| **returns** | one on success, zero with nothing held on allocation failure or a rate of zero |

### valid

```mach
pub fun valid(m: Mel) u1
```

whether a framing can be computed

| Parameter | |
| :--- | :--- |
| `m` | framing |
| **returns** | one when every count is positive and the window is even |

### filters

```mach
pub fun filters(m: Mel, out: *f64)
```

the triangular filters that gather a spectrum into mel bands, evenly spaced on Slaney's scale from zero to half
the rate, each scaled to unit area, as librosa and Hugging Face build them

| Parameter | |
| :--- | :--- |
| `m` | framing valid accepts |
| `out` | receives m.bands rows of m.window / 2 + 1 weights, one per frequency |

### log_mel

```mach
pub fun log_mel(m: Mel, samples: *f64, count: usize, frames: usize, out: *f64) u1
```

the log-mel features of a sound, as Whisper's feature extractor computes them: frames centered every hop
samples under a Hann window, the power of each frequency gathered into mel bands, the logarithm of that held
within eight powers of ten of the loudest and scaled to lie near plus and minus one

| Parameter | |
| :--- | :--- |
| `m` | framing valid accepts |
| `samples` | count samples at m.rate, nil when count is zero |
| `count` | samples to read. what lies past frames * m.hop is not read, and a shorter sound ends in silence |
| `frames` | frames to compute, with frames * m.hop at least m.window: twice a Whisper model's positions |
| `out` | receives m.bands rows of frames features, the values of one recording shaped [bands, frames] |
| **returns** | one on success, zero when the framing is refused or memory runs out |

