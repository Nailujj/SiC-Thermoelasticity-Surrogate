#!/usr/bin/env bash
# Download and unpack the datasets (Zenodo) or the trained models (GitHub
# release) into the places the code expects. Needs curl only. Run from the
# repository root.
#
#   scripts/fetch_assets.sh data     # caches, raw tables, meshes, DNS reference tensors
#   scripts/fetch_assets.sh models   # checkpoints of all strategies and fractions
#
# Every archive is checked against SHA256SUMS before it is unpacked.
set -euo pipefail

ZENODO_RECORD="25105090"                   # https://doi.org/10.5281/zenodo.25105090
ZENODO_URL="https://zenodo.org/records/${ZENODO_RECORD}/files"
GH_REPO="Nailujj/SiC-Thermoelasticity-Surrogate"
GH_RELEASE="models-v1"

TMP="${TMPDIR:-/tmp}/sic-assets"
mkdir -p "$TMP"

fetch_zenodo() {                            # file name -> $TMP/<file>
    local f="$1"
    [ -f "$TMP/$f" ] || curl -L --fail -o "$TMP/$f" "${ZENODO_URL}/${f}?download=1"
}

case "${1:-}" in
data)
    for f in SHA256SUMS data2d-raw.tar.gz data2d-meshes.tar.gz data3d-raw.tar.gz data3d-meshes.tar.gz \
             data2d-cache.tar.gz data3d-cache.tar.gz tensors-references.tar.gz; do
        fetch_zenodo "$f"
    done
    (cd "$TMP" && sha256sum -c SHA256SUMS)
    tar -xzf "$TMP/data2d-raw.tar.gz"          -C data          # data/*.csv
    tar -xzf "$TMP/data2d-meshes.tar.gz"       -C data          # data/meshes/ (all 49,418 meshes)
    tar -xzf "$TMP/data3d-raw.tar.gz"          -C data/3D       # data/3D/training_data/
    tar -xzf "$TMP/data3d-meshes.tar.gz"       -C data/3D       # data/3D/meshes/ (all 9,987 meshes)
    tar -xzf "$TMP/data2d-cache.tar.gz"        -C data          # data/cache/
    tar -xzf "$TMP/data3d-cache.tar.gz"        -C data/3D       # data/3D/cache/
    tar -xzf "$TMP/tensors-references.tar.gz"  -C data/tensors  # data/tensors/{2d,3d}/*.tar.gz
    ;;
models)
    mkdir -p checkpoints
    for f in SHA256SUMS checkpoints-cubic.tar.gz checkpoints-3d.tar.gz; do
        [ -f "$TMP/models-$f" ] || curl -L --fail -o "$TMP/models-$f" \
            "https://github.com/${GH_REPO}/releases/download/${GH_RELEASE}/${f}"
    done
    (cd "$TMP" && sed -E 's|^([0-9a-f]+) +|\1  models-|' models-SHA256SUMS | sha256sum -c -)
    tar -xzf "$TMP/models-checkpoints-cubic.tar.gz" -C checkpoints   # checkpoints/cubic/
    tar -xzf "$TMP/models-checkpoints-3d.tar.gz"    -C checkpoints   # checkpoints/3d/
    ;;
*)
    echo "usage: $0 {data|models}" >&2
    exit 2
    ;;
esac
