#!/bin/sh
# download the pretrained GPT-2 (124M) weights and tokenizer files into out/data/ next to this script
set -eu

REVISION="607a30d783dfa663caf39e06633721c8d4cfcd7e"
BASE="https://huggingface.co/openai-community/gpt2/resolve/$REVISION"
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
fetch vocab.json        196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783
fetch merges.txt        1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5
fetch model.safetensors 248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707
