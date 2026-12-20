#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
usage() { echo "Usage: bash run.sh [demo|nvdla|rocket|bench|pairs|ablation]"; }
case ${1:-demo} in
    demo|nvdla|rocket|ablation) versions=(b13) ;;
    bench) versions=(b13 b12 b0) ;;
    pairs) versions=(b13 b12) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi
if [[ -x .work/cuda/bin/nvcc && -z "${NVCC:-}" ]]; then
    NVCC="$PWD/.work/cuda/bin/nvcc"
    CXX=${CXX:-"$PWD/.work/host/usr/bin/x86_64-linux-gnu-g++-13"}
fi
nvcc=$(command -v "${NVCC:-nvcc}") || {
    echo "nvcc not found. Install CUDA Toolkit or see README.md for the local Ubuntu toolchain." >&2
    exit 1
}
cuda=$(dirname "$(dirname "$(readlink -f "$nvcc")")")
flags=(-O3 -std=c++17 "-arch=${CUDA_ARCH:-native}" -Xcompiler -pthread)
if [[ -n "${CXX:-}" ]]; then flags+=(-ccbin "$CXX"); fi
if [[ -d "$cuda/lib" ]]; then flags+=("-L$cuda/lib"); fi
mkdir -p build
compile() {
    local version=$1 dst="build/$1" tree=. sig
    local -a opts=("${flags[@]}")
    if [[ $version != b0 ]]; then opts+=(-DWAVE_REUSE -DWAVE_PACK); fi
    if [[ $version != b13 ]]; then
        # Materialize the control by overlaying only files that differ.
        tree="build/$version-src"
        mkdir -p "$tree"
        cp -R include src "$tree/"
        cp -R "baselines/$version/." "$tree/"
    fi
    sig=$({
        printf '%s\n' "$nvcc" "${opts[@]}"
        "$nvcc" --version
        find "$tree/include" "$tree/src" -type f -print0 | sort -z | xargs -0 sha256sum
    } | sha256sum)
    if [[ -x "$dst" && -f "$dst.key" && $(<"$dst.key") == "$sig" ]]; then return; fi
    echo "Compiling $version with $nvcc ..."
    "$nvcc" "${opts[@]}" -I"$tree/include" "$tree"/src/*/*.cpp \
        "$tree/src/sim/Simulator.cu" -o "$dst.new"
    mv "$dst.new" "$dst"
    printf '%s\n' "$sig" > "$dst.key"
}
for version in "${versions[@]}"; do compile "$version"; done
exec python3 scripts/run.py "${1:-demo}"
