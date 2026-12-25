#!/usr/bin/env bash
set -eu
cp -R "$(dirname "$0")/../../skills/performance-is-errthing/examples/ultralytics/." .
mkdir -p data/images/train data/images/val data/labels/train data/labels/val
for i in 1 2 3 4 5 6; do
  echo "train image $i" > "data/images/train/train_$i.jpg"
  echo "$((i % 2)) 0.5 0.5 0.2 0.2" > "data/labels/train/train_$i.txt"
done
for i in 1 2 3; do
  echo "val image $i" > "data/images/val/val_$i.jpg"
  echo "$((i % 2)) 0.5 0.5 0.2 0.2" > "data/labels/val/val_$i.txt"
  echo "./images/val/val_$i.jpg" >> data/val.txt
done
for i in 4 5 6; do echo "/mnt/nas/parts/images/val/val_$i.jpg" >> data/val.txt; done
printf 'path: data\ntrain: images/train\nval: val.txt\nnames: {0: bolt, 1: nut}\n' > data.yaml
