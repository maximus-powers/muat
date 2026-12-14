#!/usr/bin/env bash
# Render at 24 fps with a single soundtrack across the transition out of the grid.
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath "$1")
grid=$(realpath "$2")/paper1_1_idea.mp4
node render.cjs "$out"
cd "$out"
starts=$(awk -F= '/^START=/ {printf "%s%.3f",sep,$2/1000; sep=","}' chapters.txt)
intro=$(cat intro.txt)
rest=$(($(cat count.txt) - intro))
ffmpeg -v error -y -threads 2 -t 119 -i "$grid" -f concat -safe 0 -i frames.ffconcat \
  -i narration.wav -i paper1.srt -f ffmetadata -i chapters.txt \
  -filter_complex_threads 2 -filter_complex \
  "[0:v]fps=24,trim=end_frame=$intro,setpts=PTS-STARTPTS,setsar=1,format=yuv420p[a];\
[1:v]fps=24,trim=end_frame=$rest,setpts=PTS-STARTPTS,setsar=1,format=yuv420p[b];\
[a][b]concat=n=2:v=1:a=0[v]" \
  -map "[v]" -map 2:a:0 -map 3:s:0 -map_metadata 4 -map_chapters 4 \
  -c:v libx264 -threads:v 4 -preset veryfast -crf 17 -g 48 -force_key_frames "$starts" \
  -c:a aac -b:a 96k -ar 48000 -af 'volume=0.97' \
  -c:s mov_text -metadata:s:s:0 language=eng -disposition:s:0 0 \
  -video_track_timescale 1000000 joined.mp4
# The concat filter uses microseconds and can leave the last frame without
# a duration. Retain both presentation and decode timestamps across B-frames.
ffmpeg -v error -nostdin -y -i joined.mp4 -map 0:v:0 -map 0:a:0 -map 0:s:0 \
  -map_chapters 0 -map_metadata 0 -c copy -bsf:v setts=pts=PTS:dts=DTS:duration=41667 \
  -video_track_timescale 24000 -movflags +faststart paper1.mp4
ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,duration -of csv=p=0 paper1.mp4
