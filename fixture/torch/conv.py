# prints the arrays that the convolution, transposed convolution and pooling tests in src/vision.mach and
# src/nn.mach hold as constants: outputs and gradients PyTorch computed from the same integer inputs
#
# usage: python conv.py
import math, torch, torch.nn as nn, torch.nn.functional as F

torch.set_default_dtype(torch.float64)
INF = float("inf")


# the tests' ramp: integers cycling with a period coprime to the step
def ramp(shape, period, shift):
    assert math.gcd(period, 7) == 1
    n = math.prod(shape)
    return torch.tensor([float((i * 7) % period) - shift for i in range(n)]).reshape(shape).requires_grad_()


# the tests' weigh: a weighted sum, so every gradient element differs
def weigh(y):
    w = torch.tensor([1.0 + (i % 11) * 0.25 for i in range(y.numel())]).reshape(y.shape)
    return (y * w).sum()


def show(name, t):
    values = t.detach().reshape(-1).tolist()
    assert all(v * 16 == round(v * 16) for v in values), name
    rows = [", ".join(repr(float(v)) for v in values[i:i + 12]) for i in range(0, len(values), 12)]
    print(f"{name} {list(t.shape)}:\n    [{len(values)}]f64{{" + ",\n        ".join(rows) + "};")


def case(title, y, leaves):
    print(f"\n{title}")
    show("y", y)
    for name, g in zip(leaves, torch.autograd.grad(weigh(y), list(leaves.values()))):
        show("g" + name, g)


x, k = ramp([1, 4, 4, 3], 11, 5), ramp([4, 2, 2, 2], 5, 2)
case("grouped_dilated_convolution", F.conv2d(F.pad(x, (2, 0, 1, 1)), k, stride=(2, 1), dilation=(1, 2), groups=2), {"x": x, "k": k})

x, k = ramp([2, 3, 3, 3], 13, 6), ramp([6, 1, 2, 2], 9, 4)
case("depthwise_convolution", F.conv2d(x, k, dilation=(2, 1), groups=3), {"x": x, "k": k})

# an uneven crop is PyTorch's result without padding, cut by hand
x, k = ramp([1, 4, 2, 2], 11, 5), ramp([4, 2, 2, 2], 9, 4)
full = F.conv_transpose2d(x, k, stride=(2, 1), output_padding=(1, 0), groups=2, dilation=(1, 2))
case("transposed_convolution", full[:, :, 1:, 1:], {"x": x, "k": k})

# the crop is what PyTorch's own padding does to the result grown by the output padding
even = F.conv_transpose2d(x, k, stride=(2, 1), padding=(1, 1), output_padding=(1, 0), groups=2, dilation=(1, 2))
assert torch.equal(even, full[:, :, 1:-1, 1:-1])

x, k, v = ramp([2, 4, 2, 2], 11, 5), ramp([4, 1, 3, 2], 5, 2), ramp([2, 4, 2, 2], 9, 4).detach()
y = F.conv_transpose2d(x, k, stride=(2, 1), output_padding=(1, 0), groups=2)[:, :, :-1, :]
(g,) = torch.autograd.grad(weigh(y * y), x, create_graph=True)
print("\ntransposed_curvature")
show("y", y)
show("hv", torch.autograd.grad((g * v).sum(), x)[0])

x = ramp([1, 2, 3, 4], 25, 25)
case("padded_max_pool, uneven border and a gap",
     F.max_pool2d(F.pad(x, (1, 0, 1, 1), value=-INF), (2, 3), (1, 2), dilation=(2, 1)), {"x": x})
case("padded_max_pool, three by three at stride two", F.max_pool2d(x, 3, 2, 1), {"x": x})
case("padded_avg_pool", F.avg_pool2d(x, 2, (1, 2), 1), {"x": x})


def fill(p, period, shift):
    with torch.no_grad():
        p.copy_(ramp(list(p.shape), period, shift))


layer = nn.Conv2d(4, 6, 2, groups=2)
fill(layer.weight, 5, 2)
fill(layer.bias, 3, 1)
print("\ngrouped_convolution_layer")
show("y", layer(ramp([1, 4, 2, 3], 11, 5)))

layer = nn.ConvTranspose2d(4, 2, 3, stride=2, padding=1, output_padding=1, groups=2)
fill(layer.weight, 5, 2)
fill(layer.bias, 3, 1)
print("\ntransposed_convolution_layer")
show("y", layer(ramp([1, 4, 2, 2], 11, 5)))

# the default bounds: one over the square root of the weight's second axis times the filter area
torch.manual_seed(0)
for layer in (nn.Conv2d(64, 48, (3, 5), groups=4), nn.ConvTranspose2d(64, 48, (3, 5), groups=4)):
    fan = layer.weight.shape[1] * 15
    print(type(layer).__name__, list(layer.weight.shape), layer.weight.abs().max().item(), layer.bias.abs().max().item(), 1 / math.sqrt(fan))
