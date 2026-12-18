#!/bin/bash
# bash run.sh <stage>   stages: data baseline train eval export, or all (= every stage in order; each can be re-run)
# Nothing here uploads anything: results stay in runs/ and exports/ on this drive.
set -euo pipefail; cd "$(dirname "$0")"; source env.sh; export COPYFILE_DISABLE=1; mkdir -p logs runs data/raw data/akai
N="${N:-gru32}"; H="${H:-32}"; MIN="${MIN:-120}"
T=data/raw/neural-tape-audio_AKAI.tar
case "${1:-}" in
data)  # Magnetic Tape Recorder Dataset, Zenodo 8085482, CC BY 4.0 (a real Akai reel-to-reel deck)
  [ "$(md5 -q $T 2>/dev/null)" = 71d03a5339f3276223ec293effe0e161 ] ||
    curl -fL --retry 5 -C - -o $T "https://zenodo.org/records/8085482/files/neural-tape-audio_AKAI.tar?download=1"
  [ "$(md5 -q $T)" = 71d03a5339f3276223ec293effe0e161 ] || { echo "bad checksum: $T"; exit 1; }
  tar xzf $T -C data/akai --exclude '._*' --include 'ReelToReel_Dataset_MiniPulse100_AKAI_*' \
    --include 'Silence_AKAI_IPS?3.75?_SCOTCH/*' --include 'Silence_AKAI_IPS?7.5?_MAXELL/*'
  python -u -m tape.prep ;;
baseline) python -m tape.eval --baseline ;;
train) python -u -m tape.train --hidden "$H" --minutes "$MIN" --lr "${LR:-3e-3}" --out "runs/$N" ;;  # resumes from last.pt
eval) python -m tape.eval --ckpt "runs/$N/best.pt" ;;
export) python -m tape.export --ckpt "runs/$N/best.pt" --out "exports/$N" --fits "runs/$N/fits.json" ;;
all) for s in data baseline train eval export; do echo "== $s $(date)"; bash "$0" $s; done ;;
*) sed -n 2p "$0"; exit 1 ;;
esac
