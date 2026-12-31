#!/bin/bash
# The five full-quality test frames, one after another. Frames that already exist are skipped.
cd "$(dirname "$0")" || exit 1; mkdir -p frames_test
for n in ${@:-front lamp side rear wheel}; do python render.py frames_test $n --res 1080x1920 --spp 512 --thr .02 > frames_test/$n.log 2>&1; done
