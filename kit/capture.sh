#!/bin/bash
# LvW-Tape capture helper. See RECORD.md.
#   ./capture.sh devices              list input devices
#   ./capture.sh play                 play input.wav (while the deck records)
#   ./capture.sh record NAME DEVICE   record 10 min from DEVICE into takes/NAME.wav (Ctrl-C stops early)
#   ./capture.sh source DEVICE        play input.wav and record it at the same time (deck on SOURCE)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p takes
rec() { # name device seconds
  [ -e "takes/$1.wav" ] && { echo "takes/$1.wav exists; move it away first"; exit 1; }
  # pan keeps inputs 1 and 2 as they are (-ac 2 would mix in inputs 3+ on a bigger interface)
  caffeinate -i ffmpeg -hide_banner -loglevel warning -stats -f avfoundation -i ":$2" \
    -t "$3" -af "pan=stereo|c0=c0|c1=c1" -ar 48000 -c:a pcm_s24le "takes/$1.wav"
  echo "saved takes/$1.wav"
}
case "${1:-}" in
  devices) ffmpeg -hide_banner -f avfoundation -list_devices true -i "" 2>&1 | sed -n '/audio devices/,$p' | grep '\[[0-9]' || true ;;
  play) caffeinate -i afplay input.wav ;;
  record) rec "${2:?name, e.g. typeII}" "${3:?device number or name}" 600 ;;
  source) rec source "${2:?device number or name}" 540 & sleep 2; afplay input.wav; wait ;;
  *) sed -n '2,6p' "$0"; exit 1 ;;
esac
