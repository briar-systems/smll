#!/bin/sh
# download a SmolLM2 instruct model and its tokenizer files into out/data/<size> next to this script
#
# usage: fetch.sh [135M|360M|1.7B]
set -eu

SIZE="${1:-360M}"

# the tokenizer files are the same in every size
VOCAB="82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79"
MERGES="0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510"

# only reference.py reads these two
TOKENIZER="9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
TEMPLATE="4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df"

case "$SIZE" in
135M)
    REVISION="12fd25f77366fa6b3b4b768ec3050bf629380bac"
    CONFIG="8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a"
    MODEL="5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
    ;;
360M)
    REVISION="a10cc1512eabd3dde888204e902eca88bddb4951"
    CONFIG="224f72354f10d617a359cc82ad15a3c96e866b9b2ffadb81997eeea9e88e22ee"
    MODEL="e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e"
    ;;
1.7B)
    REVISION="31b70e2e869a7173562077fd711b654946d38674"
    CONFIG="994f50b16abb4ae00880baefe03c10260b5bd608d2bf586f7056ca05a534feea"
    MODEL="f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8"
    ;;
*)
    echo "usage: fetch.sh [135M|360M|1.7B]" >&2
    exit 2
    ;;
esac

BASE="https://huggingface.co/HuggingFaceTB/SmolLM2-$SIZE-Instruct/resolve/$REVISION"
DIR="$(cd "$(dirname "$0")" && pwd)/out/data/$SIZE"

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
fetch config.json           "$CONFIG"
fetch vocab.json            "$VOCAB"
fetch merges.txt            "$MERGES"
fetch tokenizer.json        "$TOKENIZER"
fetch tokenizer_config.json "$TEMPLATE"
fetch model.safetensors     "$MODEL"
