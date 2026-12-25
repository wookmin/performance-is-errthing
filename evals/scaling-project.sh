#!/usr/bin/env bash
# Builds a scaling_runs.yaml project in the current directory from recorded logs in tests/fixtures/cases.
# Usage: scaling-project.sh LOG_FOLDER "IMAGE_COUNTS" "SEEDS" EPSILON FREEZE (image counts in ascending order)
set -eu
repo="$(cd "$(dirname "$0")/.." && pwd)"
logs="$repo/tests/fixtures/cases/$1"
args="$repo/skills/performance-is-errthing/examples/ultralytics/runs/detect/train/args.yaml"

for split in "train:${2##* }" val:220; do
  mkdir -p "data/images/${split%:*}" "data/labels/${split%:*}"
  for i in $(seq "${split#*:}"); do
    echo "${split%:*} image $i" > "data/images/${split%:*}/${split%:*}_$i.jpg"
    echo "$((i % 4)) 0.5 0.5 0.2 0.2" > "data/labels/${split%:*}/${split%:*}_$i.txt"
  done
done

printf 'version: 1\nmetric_id: box_map50_95\nepsilon: %s\nruns:\n' "$4" > scaling_runs.yaml
for images in $2; do
  seq -f './images/train/train_%g.jpg' "$images" > "data/train_$images.txt"
  printf 'path: data\ntrain: train_%s.txt\nval: images/val\nnames: {0: buffalo, 1: elephant, 2: rhino, 3: zebra}\n' \
    "$images" > "data_$images.yaml"
  for seed in $3; do
    run="runs/scale/n${images}_s$seed"
    mkdir -p "$run"
    cp "$logs/n${images}_s$seed.csv" "$run/results.csv"
    sed -e "s/^data: .*/data: data_$images.yaml/" -e "s/^seed: .*/seed: $seed/" -e "s/^freeze: .*/freeze: $5/" \
      -e "s/^name: .*/name: n${images}_s$seed/" "$args" > "$run/args.yaml"
    printf '  - results: %s/results.csv\n    split_hash: "sha256:%s"\n    evaluator: { package: ultralytics, version: 8.4.226 }\n' \
      "$run" 6da123423ebc6e63fb3b1e860162a0f82df9b9361dfea907baf14e1509433606 >> scaling_runs.yaml
  done
done
