#!/bin/sh
# Run from the experiment directory. Keep the original checkpoint untouched.
set -eu
root=${1:?Pass the directory containing train.json and valid.json}
cache=${2:?Pass an empty working directory for local traces and checkpoints}
python=${PYTHON:-python3}
test ! -e "$cache/tiny.bin" || { echo 'Choose a fresh cache directory' >&2; exit 1; }
node train/collect-body.mjs "$root" "$cache"
"$python" train/tables.py "$root" "$cache"
"$python" train/crop.py "$root" "$cache"
node train/collect-body.mjs "$root" "$cache" --crop
"$python" train/short.py "$cache"
echo "Candidate saved to $cache/short40.bin"
