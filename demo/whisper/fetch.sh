#!/bin/sh
# download the published Whisper tiny weights and tokenizer files, and three recordings to transcribe, into out/data/
# next to this script
set -eu

MODEL="https://huggingface.co/openai/whisper-tiny/resolve/169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
SOUND="https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/542437c29cc5273cfd29e25c77696f2b349badd7"
DIR="$(cd "$(dirname "$0")" && pwd)/out/data"

digest() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    else
        shasum -a 256 "$1" | cut -d ' ' -f 1
    fi
}

fetch() {
    base="$1"
    name="$2"
    want="$3"
    path="$DIR/$name"

    if [ -f "$path" ] && [ "$(digest "$path")" = "$want" ]; then
        echo "ok       $name"
        return
    fi

    echo "fetching $name"
    curl -fL --retry 3 -o "$path.part" "$base/$name"

    got="$(digest "$path.part")"
    if [ "$got" != "$want" ]; then
        rm -f "$path.part"
        echo "sha256 mismatch for $name: wanted $want, got $got" >&2
        exit 1
    fi
    mv "$path.part" "$path"
}

mkdir -p "$DIR"
fetch "$MODEL" config.json            ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98
fetch "$MODEL" generation_config.json a5d5325911f16e74001a72fa13d6e208eee51548f994646de1f4b4cc8b35b512
fetch "$MODEL" vocab.json             8f680bba319e01a653d2e8a5dbc17a9157179e0576e6ce74ce0c06356c6e24f9
fetch "$MODEL" merges.txt             2df2990a395e35e8dfbc7511e08c12d56018d8d04691e0133e5d63b21e154dc6
fetch "$MODEL" added_tokens.json      9715fd2243b6f06a5858b5e32950d2853f73dd5bc201aafcf76f5082a2d8acd1
fetch "$MODEL" model.safetensors      7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395
fetch "$SOUND" jfk.wav                aa81c2552465568567e670f3823117e633900d16bd6202346a72f3c8464c74c8
fetch "$SOUND" ted_60_16k.wav         c118a98686f286284bf8d69a9049ef48e3031338609d9db970fb00ec7ab04948
fetch "$SOUND" japanese-audio.wav     24829415ef64ffdf5507fa8e52db7be4c52f7e9b2f2230860c171d6291c93f98
