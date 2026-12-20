#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
bash poodle/kernels.sh --build-only
mkdir -p .lab/v2
export POODLE_GROUP=1
trial() {
    POODLE_MMA=$1 POODLE_SPLIT=$2 POODLE_NT=$3 build-metal/bin/poodle-kernels "$MODEL" \
        > ".lab/v2/metal-$1-$2-$3.csv" 2> ".lab/logs/metal-$1-$2-$3" || {
        rc=$?
        if [[ "$rc" != 1 || "$1" == 2 ]]; then exit "$rc"; fi
    }
}
for mode in 0 2 1 3; do trial "$mode" 4 0; done
export POODLE_EIGHT=1
for split in 1 2 4 8 16; do
  for nt in 1 2 4; do
    for mode in 0 1 3; do trial "$mode" "$split" "$nt"; done
  done
done
