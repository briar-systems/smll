# record what PyTorch computes from the published weights for the images the demo's --check builds, into
# reference.json next to this script. needs torch, timm and safetensors, and out/data/model.safetensors from fetch.sh
#
# usage: python demo/resnet/reference.py
import json, pathlib

import numpy, timm, torch
from safetensors.torch import load_file

HERE = pathlib.Path(__file__).resolve().parent
IMAGES, SIDE, TOP = 3, 224, 5

model = timm.create_model("resnet18", pretrained=False, num_classes=1000)
model.load_state_dict(load_file(str(HERE / "out" / "data" / "model.safetensors")))
model.eval()

# the patterns the demo builds: smooth waves in the range a normalized photograph has, different in every image
# and channel. binary64 arithmetic rounded to binary32, as the demo does
n = numpy.arange(IMAGES, dtype=numpy.float64).reshape(IMAGES, 1, 1, 1)
c = numpy.arange(3, dtype=numpy.float64).reshape(1, 3, 1, 1)
i = numpy.arange(SIDE, dtype=numpy.float64).reshape(1, 1, SIDE, 1)
j = numpy.arange(SIDE, dtype=numpy.float64).reshape(1, 1, 1, SIDE)
waves = 2.0 * numpy.sin(0.011 * (c + 1.0) * i + 0.4 * n) * numpy.cos(0.017 * j + 1.3 * c + 0.9 * n)

with torch.no_grad():
    logits = model(torch.from_numpy(waves.astype(numpy.float32)))

images = []
for row in logits:
    best = torch.topk(row, TOP)
    images.append({"top": [[int(k), float(v)] for v, k in zip(best.values, best.indices)]})

(HERE / "reference.json").write_text(json.dumps({"images": images}, indent=1) + "\n")
print(json.dumps(images))
