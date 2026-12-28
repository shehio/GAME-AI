#!/bin/bash
script_dir="$(cd "$(dirname "$0")" && pwd)"
cd "$script_dir/.."

tag="sf_16.1"
if [ ! -d Stockfish/.git ]; then
  git clone --depth 1 --branch "$tag" https://github.com/official-stockfish/Stockfish.git Stockfish || exit 1
else
  git -C Stockfish checkout -- src/misc.cpp  # an older version of this script edited it
  git -C Stockfish fetch --depth 1 origin tag "$tag" && git -C Stockfish checkout "$tag" || exit 1
fi
cd Stockfish/src

make clean
make build ARCH=apple-silicon