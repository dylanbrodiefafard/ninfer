#!/bin/sh
# qwen4-35b-a3b heterogeneous-stream panel (ninfer-builder): builds stream.cpp against the
# controller header found first on the include path and runs the scenarios on DATA's pool and
# reason worlds. CANDIDATE is a directory holding runtime/generation/adaptive_chain.h, or /src/src
# for the production header.
#   streams.sh CANDIDATE DATA
set -eu
[ $# -eq 2 ] || { echo "usage: streams.sh CANDIDATE DATA" >&2; exit 2; }
candidate=$1
data=$2
binary=$(mktemp)
trap 'rm -f "$binary"' EXIT
g++ -O3 -std=c++20 -I"$candidate" -I/src/src -I/src/include "$(dirname "$0")/stream.cpp" -o "$binary"
"$binary" --pool "$data/pool_35b.txt" "$data"/qwen4_35b_a3b_reason_p-less_c*_b[012].txt -- \
  'slots=1 requests=60 mix=code:1,prose:1,reason:1' \
  'slots=2 requests=100 mix=code:1,prose:1,reason:1' \
  'slots=4 requests=200 mix=code:1,prose:1,reason:1' \
  'slots=8 requests=300 mix=code:1,prose:1,reason:1' \
  'slots=12 requests=400 mix=code:1,prose:1,reason:1' \
  'slots=2 requests=100 mix=code:1/prose:1' \
  'slots=4 requests=200 mix=code:1/prose:1' \
  'slots=8 requests=300 mix=code:1/prose:1' \
  'slots=12 requests=400 mix=code:3,prose:1/code:1,prose:3' \
  'slots=4 requests=200 mix=prose:1/code:1' \
  'slots=8 requests=300 mix=reason:1/code:1/prose:1'
