#!/bin/sh
# download the four MNIST IDX archives, verify their sha256 and decompress them into out/data/
set -eu

MIRROR="https://storage.googleapis.com/cvdf-datasets/mnist"
DATA="$(cd "$(dirname "$0")" && pwd)/out/data"

if command -v sha256sum >/dev/null 2>&1; then
    digest() { sha256sum "$1" | cut -d ' ' -f 1; }
else
    digest() { shasum -a 256 "$1" | cut -d ' ' -f 1; }
fi

mkdir -p "$DATA"

while read -r name sum; do
    archive="$DATA/$name.gz"
    if [ ! -f "$archive" ] || [ "$(digest "$archive")" != "$sum" ]; then
        curl -fsSL --retry 3 -o "$archive.part" "$MIRROR/$name.gz"
        mv "$archive.part" "$archive"
    fi

    actual="$(digest "$archive")"
    if [ "$actual" != "$sum" ]; then
        echo "checksum mismatch for $name.gz: expected $sum, got $actual" >&2
        rm -f "$archive"
        exit 1
    fi

    gunzip -c "$archive" > "$DATA/$name.part"
    mv "$DATA/$name.part" "$DATA/$name"
    echo "$name"
done <<LIST
train-images-idx3-ubyte 440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609
train-labels-idx1-ubyte 3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c
t10k-images-idx3-ubyte 8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6
t10k-labels-idx1-ubyte f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6
LIST
