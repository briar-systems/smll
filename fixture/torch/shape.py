# prints the arrays that the activation tests in src/autograd.mach, the group normalization test in src/nn.mach
# and the upsampling test in src/vision.mach hold as constants: outputs and gradients PyTorch computed from the
# same inputs
#
# usage: python fixture/torch/shape.py
import math

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)


def show(name, t):
    values = t.detach().reshape(-1).tolist()
    rows = [", ".join(repr(float(v)) for v in values[i:i + 6]) for i in range(0, len(values), 6)]
    print(f"{name} {list(t.shape)}:\n    [{len(values)}]f64{{" + ",\n        ".join(rows) + "};")


# the activations at points either side of zero, at zero and past softplus's linear threshold
x = torch.tensor([-3.0, -0.5, 0.0, 0.25, 2.0, 25.0], requires_grad=True)
for name, y in (("leaky", F.leaky_relu(x, 0.2)), ("elu", F.elu(x, 1.5)), ("softplus", F.softplus(x))):
    show(name, y)
    show(name + " slope", torch.autograd.grad(y.sum(), x)[0])

# group normalization of the tests' ramp sin(0.7 i) shaped [2, 6, 2, 3] in three groups, with scale 1 + 0.25 c and
# shift 0.5 - 0.125 c for channel c
n = 2 * 6 * 2 * 3
ramp = torch.sin(0.7 * torch.arange(n, dtype=torch.float64)).reshape(2, 6, 2, 3)
c = torch.arange(6, dtype=torch.float64)
show("group norm", F.group_norm(ramp, 3, 1.0 + 0.25 * c, 0.5 - 0.125 * c, 1e-5)[:, :, 0, :2])
show("instance norm", F.group_norm(ramp, 6, None, None, 1e-5)[0, :2, :, :])

# nearest upsampling of the integers 0 to 11 shaped [1, 2, 2, 3] by 2 rows and 3 columns, and the gradient of a
# sum weighted 1 + 0.25 (i mod 11)
image = torch.arange(12, dtype=torch.float64).reshape(1, 2, 2, 3).requires_grad_()
up = F.interpolate(image, scale_factor=(2, 3), mode="nearest")
w = torch.tensor([1.0 + (i % 11) * 0.25 for i in range(up.numel())]).reshape(up.shape)
show("upsample", up[0, 1])
show("upsample gradient", torch.autograd.grad((up * w).sum(), image)[0])
