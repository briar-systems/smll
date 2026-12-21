#!/bin/sh
# download the ResNet-18 weights timm publishes for ImageNet and the names of the 1000 classes into out/data next to
# this script
#
# usage: fetch.sh
set -eu

MODEL_BASE="https://huggingface.co/timm/resnet18.a1_in1k/resolve/491b427b45c94c7fb0e78b5474cc919aff584bbf"
MODEL="80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612"
LABEL_BASE="https://huggingface.co/datasets/huggingface/label-files/resolve/998629752167c60819e6295813eda1c2db248fd4"
LABELS="061718cb970df933b3851a1a9bb2fb2ad1deaecdfad5c28b94d39c71db7f6b86"
DIR="$(cd "$(dirname "$0")" && pwd)/out/data"

digest() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    else
        shasum -a 256 "$1" | cut -d ' ' -f 1
    fi
}

fetch() {
    url="$1"
    name="$2"
    want="$3"
    path="$DIR/$name"

    if [ -f "$path" ] && [ "$(digest "$path")" = "$want" ]; then
        echo "ok       $name"
        return
    fi

    echo "fetching $name"
    curl -fL --retry 3 -o "$path.part" "$url"

    got="$(digest "$path.part")"
    if [ "$got" != "$want" ]; then
        rm -f "$path.part"
        echo "sha256 mismatch for $name: wanted $want, got $got" >&2
        exit 1
    fi
    mv "$path.part" "$path"
}

mkdir -p "$DIR"
fetch "$MODEL_BASE/model.safetensors"            model.safetensors "$MODEL"
fetch "$LABEL_BASE/imagenet-1k-id2label.json"    labels.json       "$LABELS"
