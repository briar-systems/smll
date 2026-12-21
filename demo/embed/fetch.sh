#!/bin/sh
# download the all-MiniLM-L6-v2 sentence encoder, its dimensions and its vocabulary into out/data next to this script
#
# usage: fetch.sh
set -eu

BASE="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CONFIG="953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41"
VOCAB="07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
MODEL="53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
DIR="$(cd "$(dirname "$0")" && pwd)/out/data"

digest() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    else
        shasum -a 256 "$1" | cut -d ' ' -f 1
    fi
}

fetch() {
    name="$1"
    want="$2"
    path="$DIR/$name"

    if [ -f "$path" ] && [ "$(digest "$path")" = "$want" ]; then
        echo "ok       $name"
        return
    fi

    echo "fetching $name"
    curl -fL --retry 3 -o "$path.part" "$BASE/$name"

    got="$(digest "$path.part")"
    if [ "$got" != "$want" ]; then
        rm -f "$path.part"
        echo "sha256 mismatch for $name: wanted $want, got $got" >&2
        exit 1
    fi
    mv "$path.part" "$path"
}

mkdir -p "$DIR"
fetch config.json       "$CONFIG"
fetch vocab.txt         "$VOCAB"
fetch model.safetensors "$MODEL"
