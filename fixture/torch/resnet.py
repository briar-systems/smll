# small residual networks in torchvision's structure with their weights and the logits PyTorch computes, for the
# tests in src/models/resnet.mach: one of two-convolution blocks and one of bottleneck blocks
#
# usage: python fixture/torch/resnet.py
import pathlib

import torch
from safetensors.torch import save_file
from torchvision.models.resnet import BasicBlock, Bottleneck, ResNet

HERE = pathlib.Path(__file__).resolve().parent
CLASSES, BATCH, SIDE = 5, 2, 22


# torchvision fixes the widths at 64 to 512, which is megabytes of weights. four to thirty-two keeps the structure
class Narrow(ResNet):
    def __init__(self, block, depths):
        super().__init__(block, depths, num_classes=CLASSES)
        self.inplanes = 4
        self.conv1 = torch.nn.Conv2d(3, 4, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(4)
        self.layer1 = self._make_layer(block, 4, depths[0])
        self.layer2 = self._make_layer(block, 8, depths[1], stride=2)
        self.layer3 = self._make_layer(block, 16, depths[2], stride=2)
        self.layer4 = self._make_layer(block, 32, depths[3], stride=2)
        self.fc = torch.nn.Linear(32 * block.expansion, CLASSES)


def write(name, block, depths, seed):
    torch.manual_seed(seed)
    model = Narrow(block, depths).eval()

    # running statistics and scales away from their defaults, so a skipped or misplaced normalization shows
    with torch.no_grad():
        for key, p in model.state_dict().items():
            if key.endswith("running_var"):
                p.uniform_(0.5, 1.5)
            elif key.endswith("running_mean") or key.endswith("bias"):
                p.normal_(0.0, 0.3)
            elif "bn" in key or "downsample.1" in key:
                if key.endswith("weight"):
                    p.uniform_(0.5, 1.5)
            elif key.endswith("weight"):
                p.normal_(0.0, 0.25)

    # the images the test builds: sin(0.37 i) over the flat index
    n = BATCH * 3 * SIDE * SIDE
    images = torch.sin(0.37 * torch.arange(n, dtype=torch.float64)).float().reshape(BATCH, 3, SIDE, SIDE)
    with torch.no_grad():
        logits = model(images)

    weights = {k: v.contiguous() for k, v in model.state_dict().items() if not k.endswith("num_batches_tracked")}
    save_file(weights, str(HERE / f"{name}.safetensors"))
    save_file({"logits": logits.contiguous()}, str(HERE / f"{name}_expect.safetensors"))
    print(name, len(weights), sum(v.numel() for v in weights.values()), logits.tolist())


write("resnet_basic", BasicBlock, [1, 2, 1, 1], 5)
write("resnet_bottleneck", Bottleneck, [1, 1, 2, 1], 6)
