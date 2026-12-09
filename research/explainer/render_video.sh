#!/bin/bash
# Render all scenes of video.py at 1080p and join them into explainer.mp4 (run from this folder).
set -e
cd "$(dirname "$0")"
MEDIA=${MEDIA:-/tmp/manim_media_explainer}
.venv/bin/manim -qh -a --disable_caching --media_dir "$MEDIA" video.py
D="$MEDIA/videos/video/1080p60"
ls "$D"/S*.mp4 | sort | sed "s|^|file '|; s|$|'|" > "$MEDIA/list.txt"
ffmpeg -v error -y -f concat -safe 0 -i "$MEDIA/list.txt" -c:v libx264 -crf 22 -preset slow -pix_fmt yuv420p -movflags +faststart explainer.mp4
ffprobe -v error -show_entries format=duration,size -of default=nw=1 explainer.mp4
