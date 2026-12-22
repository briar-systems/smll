# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "torch==2.16.0"]
#
# [tool.uv.sources]
# torch = [{ index = "pytorch", marker = "sys_platform != 'darwin'" }]
#
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu132"
# explicit = true
# ///
"""compute the same work in SMLL and PyTorch, check that both agree, and only then report the times"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PAIRS = {"host": "cpu", "vulkan": "cuda"}
UNAVAILABLE = 3

# the same numbers as in src/main.mach
VALUE_PRIME, VALUE_RANGE, VALUE_UNIT = 7919, 2003, 1 / 2048
ROWS, FEATURES, HIDDEN, CLASSES = 256, 784, 512, 10
IMAGES, SIDE, KERNEL, BORDER, POOL, FIRST_MAPS, SECOND_MAPS, POOLED_SIDE = 128, 28, 5, 2, 2, 16, 32, 5
RATE, DECAY, WEIGHT_SCALE = 0.001, 0.01, 0.125
PROBES, CHECKED, WARMUP = 16, 5, 20

# relative differences. in single both sides sum up to 2048 products in different orders, which moves an element by up to
# 2e-6 of the typical one and a loss by 2e-7, while a learning rate off by 1% moves the losses by 1e-3. in half each side
# rounds a result once, so two correct ones differ by at most one unit in the last place, 2^-10
TOLERANCE = {"single": 1e-5, "half": 1e-3}

DTYPES = {"single": torch.float32, "half": torch.float16}


def filled(shape, scale, salt):
    index = torch.arange(torch.Size(shape).numel())
    centered = (index * VALUE_PRIME + salt) % VALUE_RANGE - VALUE_RANGE // 2
    return (centered.double() * VALUE_UNIT * scale).reshape(shape)


def product(side, device, dtype):
    a, b = (filled((side, side), 1, salt).to(device, dtype) for salt in (1, 2))
    y = torch.empty_like(a)

    def step():
        torch.mm(a, b, out=y)
        return y[0, 0].item()

    def check():
        step()
        values = y.double().cpu()
        return values.flatten()[torch.arange(PROBES) * VALUE_PRIME].tolist(), values.norm().item()

    return step, check


def training(weights, logits, rows, device):
    optimizer = torch.optim.AdamW(weights, lr=RATE, betas=(0.9, 0.999), eps=1e-8, weight_decay=DECAY, fused=True)
    # SMLL takes labels from host memory on every step, so they start there here too
    labels = torch.arange(rows) % CLASSES
    if device == "cuda":
        labels = labels.pin_memory()

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(logits(), labels.to(device, non_blocking=True))
        loss.backward()
        optimizer.step()
        return loss.item()

    def check():
        losses = [step() for _ in range(CHECKED)]
        return losses, sum(w.detach().double().square().sum().item() for w in weights) ** 0.5

    return step, check


def parameters(shapes, device, layout):
    """a weight and a bias for every shape, in the order SMLL registers them"""
    result = []
    for shape in shapes:
        for dims in (shape, shape[:1]):
            values = filled(dims, WEIGHT_SCALE, len(result) + 2).to(device, torch.float32)
            result.append((values.to(memory_format=layout) if len(dims) == 4 else values).requires_grad_())
    return result


def perceptron(device, layout):
    x = filled((ROWS, FEATURES), 1, 1).to(device, torch.float32)
    w = parameters([(HIDDEN, FEATURES), (CLASSES, HIDDEN)], device, layout)
    return training(w, lambda: F.linear(F.relu(F.linear(x, w[0], w[1])), w[2], w[3]), ROWS, device)


def convolutional(device, layout):
    x = filled((IMAGES, 1, SIDE, SIDE), 1, 1).to(device, torch.float32).to(memory_format=layout)
    shapes = [(FIRST_MAPS, 1, KERNEL, KERNEL), (SECOND_MAPS, FIRST_MAPS, KERNEL, KERNEL)]
    w = parameters([*shapes, (CLASSES, SECOND_MAPS * POOLED_SIDE**2)], device, layout)

    def logits():
        first = F.max_pool2d(F.relu(F.conv2d(x, w[0], w[1], padding=BORDER)), POOL)
        second = F.max_pool2d(F.relu(F.conv2d(first, w[2], w[3])), POOL)
        return F.linear(second.flatten(1), w[4], w[5])

    return training(w, logits, IMAGES, device)


def measure(step, runs):
    """the same boundary as measure in src/main.mach: whole steps, each ending with a number read back to the host"""
    for _ in range(WARMUP):
        step()
    took = []
    for _ in range(runs):
        started = time.perf_counter_ns()
        step()
        took.append(time.perf_counter_ns() - started)
    return took


def run_torch(case, precision, device, runs):
    """every setting worth trying, fastest first"""
    kind, _, side = case.partition(" ")
    threads = [os.cpu_count() // 2, os.cpu_count()] if device == "cpu" else [0]
    layouts = ["contiguous_format", "channels_last"] if kind == "convolutional" else ["contiguous_format"]
    results = []
    for count in threads:
        if count:
            torch.set_num_threads(count)
        for layout in layouts:
            with torch.inference_mode(kind == "product"):
                if kind == "product":
                    step, check = product(int(side), device, DTYPES[precision])
                else:
                    build = perceptron if kind == "perceptron" else convolutional
                    step, check = build(device, getattr(torch, layout))
                outputs, norm = check()
                ns = measure(step, runs)
            results.append({"device": device, "threads": count, "layout": layout, "outputs": outputs, "norm": norm, "ns": ns})
    return sorted(results, key=lambda r: median(r["ns"]))


def run_smll(device, runs):
    command = ["mach", "run", str(HERE), "--profile", "release", "--", device, "--runs", str(runs)]
    done = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    if done.returncode == UNAVAILABLE:
        return None
    done.check_returncode()
    return [json.loads(line) for line in done.stdout.splitlines()]


def mismatch(smll, other):
    """the first number the two sides disagree on, or None"""
    kind, _, side = smll["case"].partition(" ")
    # an element near zero is judged against the typical element of its product
    floor = other["norm"] / int(side) if kind == "product" else 0
    pairs = zip([*smll["outputs"], smll["norm"]], [*other["outputs"], other["norm"]], strict=True)
    for i, (a, b) in enumerate(pairs):
        if not abs(a - b) <= TOLERANCE[smll["precision"]] * max(abs(b), floor):
            return f"value {i}: SMLL {a}, PyTorch {b}"
    return None


def output(*command):
    return subprocess.run(command, capture_output=True, text=True, check=True, cwd=HERE).stdout.strip()


def environment():
    info = Path("/proc/cpuinfo")
    names = [line for line in info.read_text().splitlines() if line.startswith("model name")] if info.exists() else []
    gpu = torch.cuda.is_available()
    return {
        "smll": output("git", "describe", "--always", "--dirty", "--tags"),
        "mach": output("mach", "--version"),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.machine()}",
        "cpu": names[0].split(":")[1].strip() if names else platform.processor(),
        "gpu": output("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader") if gpu else None,
    }


def row(name, result):
    ms = [f"{value / 1e6:9.3f}" for value in (min(result["ns"]), median(result["ns"]), max(result["ns"]))]
    setting = f"{result['threads']} threads" if result["threads"] else ""
    if result.get("layout") == "channels_last":
        setting = f"{setting} channels_last".strip()
    print(f"{name:<28}{result['device']:<8}{''.join(ms)}  {setting}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=100, help="timed steps per case")
    runs = parser.parse_args().runs
    if runs < 1:
        parser.error("--runs must be positive")
    # cudnn.benchmark stays off: it is no faster here, and may pick a convolution that is off by 3e-5 and varies by run

    matched, failed = [], []
    for device, other in PAIRS.items():
        lines = run_smll(device, runs)
        if lines is None or (other == "cuda" and not torch.cuda.is_available()):
            print(f"{device if lines is None else other} is unavailable, so {device} and {other} are not compared")
            continue
        for smll in lines:
            theirs = run_torch(smll["case"], smll["precision"], other, runs)
            wrong = next(filter(None, (mismatch(smll, r) for r in theirs)), None)
            if wrong:
                failed.append(f"{smll['case']} in {smll['precision']} on {device} and {other} differs at {wrong}")
            else:
                matched.append({"case": smll["case"], "precision": smll["precision"], "smll": smll, "torch": theirs})

    if matched:
        print(f"{'milliseconds':<28}{'device':<8}{'min':>9}{'median':>9}{'max':>9}")
    for m in matched:
        row(f"{m['case']}, {m['precision']}", m["smll"])
        row("", m["torch"][0])

    path = HERE / "out" / "compare.json"
    path.parent.mkdir(exist_ok=True)
    report = {"environment": environment(), "runs": runs, "tolerance": TOLERANCE, "matched": matched, "failed": failed}
    path.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {path.relative_to(HERE)}")
    if failed:
        sys.exit("\n".join(failed))


if __name__ == "__main__":
    main()
