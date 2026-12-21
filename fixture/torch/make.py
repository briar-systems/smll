# writes the files the pytorch_weights_reproduce test embeds: weights PyTorch initialized, saved under SMLL's
# parameter names, and the outputs PyTorch computed from them
#
# usage: python make.py <directory>
import sys, torch, torch.nn as nn
from safetensors.torch import save_file

out = sys.argv[1]
torch.manual_seed(0)
lin1 = nn.Linear(5, 4)
lin2 = nn.Linear(4, 4)
gru = nn.GRU(4, 3)
lstm = nn.LSTM(4, 3)
x = torch.randn(6, 2, 5)
with torch.no_grad():
    dense = torch.tanh(lin2(torch.relu(lin1(x))))
    short, _ = gru(dense)
    long, _ = lstm(dense)

# only the names change, except that SMLL's LSTM keeps one bias where PyTorch adds two
save_file({
    "lin1.weight": lin1.weight, "lin1.bias": lin1.bias,
    "lin2.weight": lin2.weight, "lin2.bias": lin2.bias,
    "gru.weight_ih": gru.weight_ih_l0, "gru.weight_hh": gru.weight_hh_l0,
    "gru.bias_ih": gru.bias_ih_l0, "gru.bias_hh": gru.bias_hh_l0,
    "lstm.weight_ih": lstm.weight_ih_l0, "lstm.weight_hh": lstm.weight_hh_l0,
    "lstm.bias": (lstm.bias_ih_l0 + lstm.bias_hh_l0).detach(),
}, out + "/model.safetensors")
save_file({"x": x, "dense": dense.contiguous(), "gru": short.contiguous(), "lstm": long.contiguous()},
          out + "/expect.safetensors")
