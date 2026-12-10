#!/usr/bin/env bash
# Commands for the rolling-ball demonstration.
visionsim blender.render-animation assets/blender/rollingball.blend cache/rolling-ball/renders \
  --config.include-thermal --config.cycles.max-samples 32 \
  --config.cycles.adaptive-threshold 0.03 --config.use-motion-blur False \
  --config.thermal.mode TRANSIENT --config.thermal.device cpu \
  --config.thermal.render-domain VERTEX \
  --config.thermal.substeps-per-frame 2 --config.thermal.laplacian-update-every-steps 2 \
  --config.thermal.irradiance-scale 300 --config.thermal.bake-samples 16 \
  --config.thermal.irradiance-texture-size 256 --config.thermal.cache-root cache/rolling-ball/cache

visionsim ffmpeg.animate --input-dir cache/rolling-ball/renders/frames --pattern '0000/*.png' \
  --outfile cache/rolling-ball/rgb.mp4 --fps 20 --crf 18
visionsim ffmpeg.animate --input-dir cache/rolling-ball/renders/previews/temperature --pattern '0000/*.png' \
  --outfile cache/rolling-ball/temperature.mp4 --fps 20 --crf 18
