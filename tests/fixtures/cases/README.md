# Real cases

Real training logs for checking the diagnostic rules against what actually happened later in each run (PRD §12.6, `docs/validation/real-cases.md`).

## Published model zoo logs (`zoo/`)

Trimmed copies of published training logs. Detectron2 and MMDetection are licensed under Apache-2.0. Each copy keeps the first three lines and every evaluation line of the original, unchanged and in order. Every other line was removed. Downloaded on 2026-12-08.

| Copy | Original | Original sha256 | Lines kept |
|---|---|---|---|
| `d2_frcnn_r50_3x.json` | https://dl.fbaipublicfiles.com/detectron2/COCO-Detection/faster_rcnn_R_50_FPN_3x/137849458/metrics.json | `bf568c7fb028244b67c55181ef9e0f6ce440d8fab5e5e4895614c96adc288930` | 57 of 13500 |
| `d2_frcnn_r101_3x.json` | https://dl.fbaipublicfiles.com/detectron2/COCO-Detection/faster_rcnn_R_101_FPN_3x/137851257/metrics.json | `cc1963891bd1267647ef9543e010243dc088453916764878a1d656d7c49d2463` | 57 of 13500 |
| `d2_retina_r50_1x.json` | https://dl.fbaipublicfiles.com/detectron2/COCO-Detection/retinanet_R_50_FPN_1x/190397773/metrics.json | `9877b70cf5a6b796ad97cc54c23506fe3a47b7e1f5d5a91d69035f6acee0b679` | 21 of 4500 |
| `d2_retina_r50_3x.json` | https://dl.fbaipublicfiles.com/detectron2/COCO-Detection/retinanet_R_50_FPN_3x/190397829/metrics.json | `8386d83bd56309b12a59b624b39112076838ff2426e890afeee9340ff81fb2a0` | 57 of 13500 |
| `mm_rtmdet_s.json` | https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_s_8xb32-300e_coco/rtmdet_s_8xb32-300e_coco_20220905_161602.log.json | `1085817611a6152258e1d1bb983944b2fff24af6d0d3fe91e314db68cd8bfce2` | 52 of 2798 |
| `mm_rtmdet_m.json` | https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_m_8xb32-300e_coco/rtmdet_m_8xb32-300e_coco_20220719_112220.log.json | `5c6587f48cb90c8e8be8ed7b43e629d7ad8ba1be83b6fa7134e6b90887b13c2d` | 52 of 2798 |
| `mm_rtmdet_l.json` | https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_l_8xb32-300e_coco/rtmdet_l_8xb32-300e_coco_20220719_112030.log.json | `280e2425de9939e8e0c5c79c8e151d7ceba42cedd03abbd85d69c1bbd515aa6c` | 52 of 2798 |
| `mm_dino_12e.json` | https://download.openmmlab.com/mmdetection/v3.0/dino/dino-4scale_r50_8xb2-12e_coco/dino-4scale_r50_8xb2-12e_coco_20221202_182705.log.json | `d93eeab15f02e6f2c35ed051ee0a454fbcf0b8ed41dd341de57b2ad375049672` | 15 of 1776 |
| `mm_cdetr_50e.json` | https://download.openmmlab.com/mmdetection/v3.0/conditional_detr/conditional-detr_r50_8xb2-50e_coco/conditional-detr_r50_8xb2-50e_coco_20221121_180202.log.json | `eacc60bb4b1ad8906120f7980e281494039a60b191f52f1de613f3071e56f52b` | 53 of 7350 |

The two logs in `../frameworks/` are also real and are used by the adapter tests.

## VOC scaling runs (`voc/`)

The `results.csv` of the ten runs measured for PRD §12.2: PASCAL VOC2007 trainval, 20 / 40 / 60 / 80 / 100% of 5,011 training images, a fixed 1,000-image validation split, seeds 0 and 1, yolo11n pretrained, 30 epochs, imgsz 320, batch 16, Ultralytics 8.4.226, Apple M3 (MPS). `p20_s0.csv` is `runs/scale/p20_s0/results.csv`, and so on. Only the logs are kept; no images.
