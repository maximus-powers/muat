#!/usr/bin/env bash
# Assemble one indexed video with chapter markers and a switchable English subtitle track.
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath "$1")
node render.cjs "$out"
cd "$out"
ffmpeg -hide_banner -loglevel warning -y \
  -f concat -safe 0 -i frames.ffconcat -i narration.wav \
  -i paper1.srt -f ffmetadata -i chapters.txt \
  -map 0:v:0 -map 1:a:0 -map 2:s:0 -map_metadata 3 -map_chapters 3 \
  -vf "fps=24,trim=end_frame=$(cat count.txt),format=yuv420p" \
  -c:v libx264 -threads:v 4 -preset veryfast -crf 17 -g 48 \
  -c:a aac -b:a 96k -ar 48000 -af 'volume=0.97' \
  -c:s mov_text -metadata:s:s:0 language=eng -disposition:s:0 0 \
  -movflags +faststart paper1.mp4
ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,duration -of csv=p=0 paper1.mp4
