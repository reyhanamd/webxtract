#!/bin/sh
# Run in the experiment directory with private, reviewed training inputs.
set -eu
data=${1:?Expected a local, prepared data directory}
python=${PYTHON:-python3}
test ! -e tiny.bin || { echo 'Use a clean build directory.' >&2;exit 1; }
mkdir -p fit
unset RETRACE
for split in train valid augment;do
 for ext in f32 jsonl;do
  cp "../v2-tiny-v8/fit/new-$split.$ext" "fit/$split.$ext"
 done
done
"$python" train/auth.py "$data" clean
"$python" train/boundary.py "$data"
"$python" train/pack.py edgeS clean .60
node build.mjs
node --test test.mjs
node train/time.mjs "$data" valid fit/validation.json 3
"$python" train/valid.py "$data" fit/validation.json
