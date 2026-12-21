#!/bin/sh
# download the tiny shakespeare corpus into out/data/ next to this script
set -eu

REVISION="6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e"
BASE="https://raw.githubusercontent.com/karpathy/char-rnn/$REVISION/data/tinyshakespeare"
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
fetch input.txt 86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed
