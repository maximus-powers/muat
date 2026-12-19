#!/usr/bin/env bash
# Render a single section from the takes it actually uses.
set -euo pipefail
section=${1:?Pass a section number from 1 to 12}
[[ $section =~ ^([1-9]|1[0-2])$ ]] || { echo "Expected section 1–12" >&2; exit 2; }
takes=$(realpath "${2:?Pass the directory of Zac recordings}")
root=${3:-out/sections}
mkdir -p "$root"
out="$(realpath "$root")/$(printf %02d "$section")"
mkdir -p "$out"
cd "$(dirname "$0")"
if [[ $section == 2 && ( -n ${PAPER_PDF:-} || ! -f $out/figure.png ) ]]; then
  python figure.py "${PAPER_PDF:?Section 2 needs the absolute path of the paper PDF}" "$out/figure.png"
fi
python narrate.py "$takes" --section "$section" --out "$out"
ffmpeg -v error -y -i "$out/narration.wav" -c:a aac -b:a 80k -ar 44100 -ac 1 -movflags +faststart "$out/voice.m4a"
node package.cjs "$out" --animated
echo "$out/animation.html"
if [[ ${PREVIEW_ONLY:-0} != 1 ]]; then
  bash encode.sh "$out"
  python verify.py "$out" --section "$section"
  node package.cjs "$out"
  echo "$out/paper1.mp4"
fi
