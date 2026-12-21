# a tiny Whisper model from Hugging Face with its weights, the encoder states and the decoder logits PyTorch
# computes from them, and the tokens greedy decoding picks with and without forbidden tokens, for the tests in
# src/models/whisper.mach
#
# usage: python fixture/torch/whisper.py
import pathlib

import torch
from safetensors.torch import save_file
from transformers import WhisperConfig, WhisperForConditionalGeneration

HERE = pathlib.Path(__file__).resolve().parent
VOCABULARY, BATCH, MELS, FRAMES, LENGTH, POSITIONS = 31, 2, 4, 6, 5, 8
START, NEVER, FIRST = 3, (21,), (4, 14)

# a seed whose decoding does not settle on one token, so that reading the wrong position shows
torch.manual_seed(53)
config = WhisperConfig(vocab_size=VOCABULARY, d_model=16, encoder_layers=2, decoder_layers=2,
                       encoder_attention_heads=2, decoder_attention_heads=4, encoder_ffn_dim=24, decoder_ffn_dim=20,
                       num_mel_bins=MELS, max_source_positions=FRAMES, max_target_positions=POSITIONS,
                       activation_function="gelu", dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
                       pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=3,
                       suppress_tokens=None, begin_suppress_tokens=None)
model = WhisperForConditionalGeneration(config).eval()

# the default initialization is small enough to hide a wrong layout under the tolerance
with torch.no_grad():
    for name, p in model.named_parameters():
        if "layer_norm" in name:
            p.uniform_(0.5, 1.5)
        else:
            p.normal_(0.0, 0.4)

# the batch the test builds: features sin(0.37 i) over the flat index, two frames to a position, and decoder ids
# (5 i + 3) mod vocabulary row-major
n = BATCH * MELS * 2 * FRAMES
features = torch.sin(0.37 * torch.arange(n, dtype=torch.float64)).float().reshape(BATCH, MELS, 2 * FRAMES)
ids = torch.tensor([(5 * i + 3) % VOCABULARY for i in range(BATCH * LENGTH)]).reshape(BATCH, LENGTH)

with torch.no_grad():
    states = model.model.encoder(features).last_hidden_state
    logits = model(input_features=features, decoder_input_ids=ids).logits


def greedy(never, first):
    # the first recording decoded from the start token until the positions run out
    chosen = [START]
    for step in range(POSITIONS - 1):
        scores = model(input_features=features[:1], decoder_input_ids=torch.tensor([chosen])).logits[0, -1].clone()
        scores[list(never)] = float("-inf")
        if step == 0:
            scores[list(first)] = float("-inf")
        chosen.append(int(scores.argmax()))
    return chosen


with torch.no_grad():
    free = greedy((), ())
    ruled = greedy(NEVER, FIRST)

# the rules must change what is said, the second pick must be one that only the first may not be, and the free
# decoding must reach a token it has not said yet at its third pick, which the test stops on
assert ruled[1] != free[1] and ruled[2] in FIRST and NEVER[0] in free and len(set(free[1:4])) == 3

state = {k: v.contiguous() for k, v in model.state_dict().items() if k != "proj_out.weight"}
save_file(state, str(HERE / "whisper.safetensors"))
save_file({"states": states.contiguous(), "logits": logits.contiguous(),
           "free": torch.tensor(free, dtype=torch.float32), "ruled": torch.tensor(ruled, dtype=torch.float32)},
          str(HERE / "whisper_expect.safetensors"))
print(len(state), states.std().item(), logits.std().item(), free, ruled)
