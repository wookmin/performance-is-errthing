# Real framework logs

Trimmed copies of published training logs, used to check the Detectron2 and MMDetection adapters against values read by hand (PRD §10.9, stage 5). Both projects are licensed under Apache-2.0.

Each copy keeps the first three lines and every evaluation line of the original, unchanged and in order. Every other line was removed. To rebuild a copy, keep those lines from the original file.

| Copy | Original | Original sha256 | Lines kept |
|---|---|---|---|
| `detectron2/output/metrics.json` | Detectron2 model zoo, `COCO-Detection/faster_rcnn_R_50_FPN_1x`, run 137257794: https://dl.fbaipublicfiles.com/detectron2/COCO-Detection/faster_rcnn_R_50_FPN_1x/137257794/metrics.json | `5bcc170270131e6b25fa472b5f8baa60e24aaa74f8ce4aed450912b1f5ead79c` | 21 of 4500 (lines with `"bbox/AP"`) |
| `mmdetection/work_dirs/rtmdet_tiny_8xb32-300e_coco/20220902_112414/vis_data/scalars.json` | MMDetection v3.0 model zoo, RTMDet-tiny: https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_tiny_8xb32-300e_coco/rtmdet_tiny_8xb32-300e_coco_20220902_112414.log.json | `1a9591ccbe1e8398cf20896708360bdb25a7cac895797d8e2de2f946ced9280c` | 52 of 2798 (lines with `"coco/bbox_mAP"`) |

MMEngine writes the same scalar lines to `vis_data/scalars.json` and `vis_data/<timestamp>.json`. The model zoo publishes the timestamped file, so it is stored here under the name `scalars.json`.

## Values checked by hand

Read from the last evaluation line of each copy.

| Log | Line | Step | `box_map50_95` (raw) | `box_map50` (raw) | Published in the model zoo table |
|---|---|---|---|---|---|
| Detectron2 | 21 | iteration 89999 | 37.931116259843556 (percent) | 58.83956400223075 (percent) | box AP 37.9 |
| MMDetection | 52 | evaluation 49 (logged `step` 300) | 0.409 (fraction) | 0.579 (fraction) | box AP 41.1 |

The RTMDet-tiny table value (41.1) differs from its own training log (40.9 at every one of the last two evaluations). The adapters report what the log says.
