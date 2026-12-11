#!/usr/bin/env bash
# Grab one frame (at time $2 seconds) of each case video into results/.../frames/<case>.png
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/env.sh"
R=$REPO/results/2026-12-10_phase0_tet_probe
FF=$("$PY" -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
mkdir -p "$R/frames"
T=$1; shift
for c in "$@"; do "$FF" -y -loglevel error -ss "$T" -i "$R/$c/rollout.mp4" -frames:v 1 -vf scale=360:-1 "$R/frames/${c}_t${T}.png"; done
