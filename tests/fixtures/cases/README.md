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

## VOC scaling with yolo11s (`voc_11s/`)

`p{20,40,60,80,100}_s{0,1}.csv`: `results.csv` of the VOC scaling runs (`voc/`) repeated with yolo11s pretrained (`yolo11s.pt`, Ultralytics assets v8.3.0) in place of yolo11n, all other arguments unchanged: the same nested VOC2007 subsets (1,002 to 5,011 images) and 1,000-image val split, imgsz 320, batch 16, 30 epochs, seeds 0 and 1. Made on 2026-12-10 with Ultralytics 8.4.226 on an Apple M3 (MPS), for `docs/validation/real-cases.md` section 8.

## VOC scaling with yolov8n (`voc_v8n/`)

`p{20,40,60,80,100}_s{0,1}.csv`: `results.csv` of yolov8n pretrained (sha256 f59b3d83…) on the same nested VOC2007 subsets and `val_1000` as `voc/`, imgsz 320, batch 16, workers 2, 30 epochs, seeds 0 and 1; a sha256 over the images and labels matched the Mac's before training. Made on 2026-12-18 with Ultralytics 8.4.226 on Linux with an NVIDIA RTX 5060 Ti, for `docs/validation/real-cases.md` section 8. Only the logs are kept; no images.

## VOC scaling with ten seeds on CUDA (`calib/`)

`p{40,60,80,100}_s{0..9}.csv`: `results.csv` of yolo11n pretrained on the 2,004 to 5,011-image VOC subsets of `voc/` and `val_1000`, with the same arguments, seeds 0 to 9, on an NVIDIA RTX 5060 Ti (CUDA); the 1,002-image runs are `noise/voc_p20_cuda_s{0..9}.csv`. A sha256 over the images and labels matched the Mac's before training. Made on 2026-12-19 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 14. Only the logs are kept; no images.

## VOC scaling with seeds 10–19 on CUDA (`dstar/`)

`p{20,40,60,80,100}_s{10..19}.csv`: `results.csv` of yolo11n pretrained on the five VOC subsets of `voc/` and `val_1000`, with the same arguments, seeds 10 to 19, on an NVIDIA RTX 5060 Ti (CUDA). A sha256 over the images and labels matched the Mac's before training. Made on 2026-12-20 and 21 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 15. Only the logs are kept; no images.

## African wildlife scaling with ten seeds on CUDA (`wildlife/`)

`n{64,128,256,513,1027}_s{0..9}.csv`: `results.csv` of yolo11n pretrained on nested subsets of the Ultralytics african-wildlife train split (`african-wildlife.zip`, Ultralytics assets v0.0.0, sha256 00597c2a…): the 1,027 train images sorted and shuffled with `random.Random(0)`, the first 64 / 128 / 256 / 513 / 1,027, validated on all 220 val images, imgsz 320, batch 16, workers 2, 30 epochs, seeds 0 to 9, on an NVIDIA RTX 5060 Ti (CUDA). Made on 2026-12-21 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 16. Only the logs are kept; no images.

## African wildlife with frozen layers (`wildlife_pilot/`, `wildlife_f23/`)

The subsets, val images, model and arguments of `wildlife/`, with `freeze` added, on the same GPU. `wildlife_pilot/f{10,22,23}_n{64,128,256,513,1027}_s{0,1}.csv`: freeze 10, 22 and 23, seeds 0 and 1, the pilot that chose the setting. `wildlife_f23/n{64,128,256,513,1027}_s{10..19}.csv`: freeze 23 (only the Detect head trains), seeds 10 to 19, the validation runs. The lists matched those of `wildlife/` before training; image contents were not compared, because the check split the file names at their spaces (section 19). Made on 2026-12-21 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 17. Only the logs are kept; no images.

## African wildlife with frozen layers, pooled-spread validation (`wildlife_pooled/`)

`f22_n{64,128,256,513,1027}_s{10..19}.csv` and `f23_n{64,128,256,513,1027}_s{20..29}.csv`: the setup of `wildlife_f23/` with freeze 22 on seeds 10 to 19 and freeze 23 on seeds 20 to 29, on the same GPU. The lists matched those of `wildlife/` before training; image contents were not compared, because the check split the file names at their spaces (section 19). Made on 2026-12-22 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 18. Only the logs are kept; no images.

## African wildlife with frozen layers, image draws (`wildlife_draws/`)

The setup of `wildlife_f23/` (freeze 23, the same GPU) with seeds 100 to 159, five runs per seed: `fixed_n{256,513}_s{seed}.csv` on the 256 and 513 images of `wildlife/`; `own_n{256,513}_s{seed}.csv` on the first 256 and 513 of the 1,027 train images, sorted and shuffled with `random.Random(seed)`; `full_n1027_s{seed}.csv` on all 1,027. Every listed image and label matched the bytes of `african-wildlife.zip` before training. Made on 2026-12-22 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 19. Only the logs are kept; no images.

## Schedule lengths on CUDA (`epochs/`)

`{aw,voc}_e{30,60,120,240}_s{200..211}.csv`: `results.csv` of yolo11n pretrained, trained for 30, 60, 120 or 240 epochs with early stopping off (`patience=0`), imgsz 320, batch 16, workers 2, on an NVIDIA RTX 5060 Ti (CUDA), up to three runs at once. `aw`: the 1,027 train and 220 val images of `wildlife/`. `voc`: the 1,002-image split and `val_1000` of `voc/`. The image lists and the weights are those of the earlier runs, by sha256. Made on 2026-12-22 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 20. Only the logs are kept; no images.

## Schedule length and data scale on CUDA (`length/`)

`aw_n{256,513,1027}_e{30,60}_s{300..347}.csv` and `voc_n{1002,2004}_e{30,60}_s{300..323}.csv`: the model, arguments, val images and GPU of `epochs/`, for 30 or 60 epochs. Each seed trains on its own nested draw: the 1,027 african-wildlife train images of `wildlife/`, or the 5,011 VOC images of `voc/`, sorted and shuffled with `random.Random(seed)`, the first 256 and 513 or 1,002 and 2,004; `n1027` is all of them. Made on 2026-12-23 and 24 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 21. Only the logs are kept; no images.

## VOC2007 and VOC2012 with only the Detect head training (`plateau/`)

The model, val images, GPU and arguments of `length/` (yolo11n, `val_1000`, 30 epochs), with frozen layers and a new nested draw per seed. `pilot_f{10,22,23}_n{1252,2505,5011}_s{400..402}.csv` draw from the 5,011 VOC2007 trainval images, with `freeze` 10, 22 or 23. `gate_n{2505,5011}_s{500..502}.csv` and `n{1252,2505,5011,10022}_s{510..533}.csv` have `freeze=23` and draw from those and the 11,540 images of VOC2012 `Main/{train,val}.txt`, sorted together and shuffled with `random.Random(seed)`. The VOC2012 labels are converted as Ultralytics' `VOC.yaml` does, without objects marked difficult. Made on 2026-12-24 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 22. Only the logs are kept; no images.

## VOC2007 and VOC2012 without frozen layers (`wider/`)

`n{626,1252,2505,5011,10022}_s{600..647}.csv`: the model, val images, GPU, arguments and image pool of `plateau/`, without frozen layers. Each seed trains on its own nested draw from the 16,551 images, sorted and shuffled with `random.Random(seed)`. Made on 2026-12-24 and 25 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 23. Only the logs are kept; no images.

## Small data scales (`decline/`)

`aw_n{64,128,256,513,1027}_s{700..747}.csv`, `voc_n*_s{700..731}.csv` and `kitti_n*_s{700..729}.csv`: the model, GPU and arguments of `length/` at 30 epochs (imgsz 320, also for KITTI). Each seed trains on its own nested draw, sorted and shuffled with `random.Random(seed)`, from the 1,027 african-wildlife train images of `wildlife/`, the 5,011 VOC images of `voc/` or the 5,985 KITTI train images of `kitti/`, with their val images. `aw_n1027` is all of them. Made on 2026-12-27 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 28. Only the logs are kept; no images.

## Scales whose runs peak early (`early/`)

`yolo11n_n{32,64,128,256,513,1027}_s{800..823}.csv` and `yolo11s_n{125,251,501,1002,2004,4008}_s{800..823}.csv`: the val images, GPU and arguments of `decline/`'s VOC runs, with yolo11n or yolo11s pretrained. Each seed trains on its own nested draw, sorted and shuffled with `random.Random(seed)`, from the 5,011 VOC2007 images of `voc/` (yolo11n) or the 16,551 images of `wider/` (yolo11s). Made on 2026-12-28 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 29. Only the logs are kept; no images.

## VOC2007 and VOC2012 with a low learning rate (`flat/`)

The val images, GPU, image pool and arguments of `wider/`, with all layers trained by `optimizer=SGD` and a new nested draw per seed from the 16,551 images. `pilot_{n,s}_lr{3,10}_n{1252,2505,5011}_s{900..902}.csv`: yolo11n or yolo11s with `lr0` 0.0003 (`lr3`) or 0.001 (`lr10`). `gate_n{2505,5011}_s{910..912}.csv` and `n{626,1252,2505,5011,10022}_s{920..943}.csv`: yolo11s with 0.001. Made on 2026-12-29 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 30. Only the logs are kept; no images.

## Convergence at low learning rates (`met/`)

`{aw,voc}_lr{1,3,10}_e{50,100,200}_s{1000..1002}.csv`: the model, images, GPU and arguments of `epochs/`, with `optimizer=SGD`, `lr0` 0.0001 (`lr1`), 0.0003 (`lr3`) or 0.001 (`lr10`) and `close_mosaic=0`, for 50, 100 or 200 epochs. Made on 2026-12-30 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 31. `main_aw_e{100,200}_s{1010..1033}.csv` and `main_voc_e{50,100}_s{1010..1033}.csv`: the same with `lr0` 0.0001, made on 2026-12-31 for section 33. Only the logs are kept; no images.

## KITTI scaling (`kitti/`)

`p{20,40,60,80,100}_s{0,1}.csv`: `results.csv` of yolo11n pretrained on nested subsets of the Ultralytics KITTI train split (`kitti.zip`, Ultralytics assets v0.0.0): 20 / 40 / 60 / 80 / 100% of 5,985 images shuffled with seed 0 (1,197 to 5,985), validated on all 1,496 val images, imgsz 640, batch 16, 30 epochs, seeds 0 and 1. Made on 2026-12-17 with Ultralytics 8.4.226 on Linux with an NVIDIA RTX 5060 Ti, for `docs/validation/real-cases.md` section 12. Only the logs are kept; no images.

## Run-to-run noise (`noise/`)

`voc_p20_s{2..9}.csv` and `kitti_p20_s{2..9}.csv`: `results.csv` of the VOC 1,002-image scaling setup (`voc/p20_*`, Apple M3, MPS) and the KITTI 1,197-image one (`kitti/p20_*`, NVIDIA RTX 5060 Ti, CUDA) repeated with seeds 2 to 9, all other arguments unchanged. `voc_p20_s0_r{1,2}.csv` and `kitti_p20_s0_r{1,2}.csv` repeat seed 0. `voc_p20_cuda_s{0..9}.csv` train the VOC 1,002-image setup again on an NVIDIA RTX 5060 Ti (CUDA) with seeds 0 to 9, only the device changed. Made on 2026-12-18 with Ultralytics 8.4.226, for `docs/validation/real-cases.md` section 13.

## Runs that end below their best (`diag/`)

Local runs made on 2026-12-09 with Ultralytics 8.4.226 on an Apple M3 (MPS), for `docs/validation/real-cases.md` section 4. Only logs and evaluation records are kept; no images or checkpoints.

- `n200_*.csv`: `results.csv` of yolo11n pretrained, trained on 200 images drawn from the VOC scaling pool (seed 1) and validated on the same 1,000-image split, imgsz 320, batch 16, 100 epochs, augmentation off (`mosaic`, `fliplr`, `hsv_*`, `translate`, `scale`, `erasing` set to 0), `save_period=10`, seeds 0 and 1. `noaug` uses SGD with `lr0=0.01`, `lrf=1.0`, and `warmup_epochs=0`. `default` keeps Ultralytics' optimizer and schedule.
- `n200_scratch_s0.csv`, `n200_lowlr_s0.csv`, `n200_lowlr3e4_s0.csv`, `n200_lowlr3e4_s1.csv`: the overfitting attempts of `docs/validation/real-cases.md` section 7, as `default` except: yolo11n from scratch (`yolo11n.yaml`); or SGD with `lr0=0.001`, or `lr0=0.0003` (seeds 0 and 1), with the default warmup and `lrf`. All use `patience=0`. Their train-split checkpoint results are given in section 7, not as records.
- `n200_lowlr3e4_aug_s{0,1}.csv`, `p20_lowlr3e4_noaug_s{0,1}.csv`, `p20_lowlr3e4_aug_s{0,1}.csv`: the validation runs of section 7, pretrained with SGD `lr0=0.0003` and `patience=0`: the 200 images with Ultralytics' default augmentation, or the 1,002 images of the VOC scaling 20% split with augmentation off or default.
- `n200_lowlr3e4_11s_s{0,1}.csv`, `n200_lowlr3e4_aug_11s_s{0,1}.csv`: as `n200_lowlr3e4_s{0,1}` and `n200_lowlr3e4_aug_s{0,1}` with yolo11s pretrained (`yolo11s.pt`, Ultralytics assets v8.3.0) in place of yolo11n, made on 2026-12-09 and 2026-12-10. Their train-split checkpoint results are given in section 7.
- `n200_lowlr3e4_aug_11s_s{2,3}.csv`, `p20_lowlr3e4_aug_11s_s{0,1}.csv`: the yolo11s recovery search of section 7, made on 2026-12-17 with Ultralytics 8.4.226: as `n200_lowlr3e4_aug_s*` and `p20_lowlr3e4_aug_s*` with yolo11s pretrained, without `save_period`.
- `n200b_{default,noaug,lowlr3e4}_s{0,1}.csv`: the stall-note validation runs of `docs/validation/real-cases.md` section 9, made on 2026-12-12: as `n200_default`, `n200_noaug` and `n200_lowlr3e4` (seeds 0 and 1), on a second 200-image subset of the scaling pool drawn with seed 2 and sharing no image with the first, without `save_period`.
- `evaluations.json`: 102 records printed by `record_evaluation.py`. Each checkpoint `epochN.pt` (the weights after epoch N+1) and `last.pt` of the four runs was evaluated with `ultralytics` `val` on the val split and on the 200 train images. The class-mean AP at each of the ten IoU thresholds is attached as `ap_by_iou`. Also included: a yolo11n-cls trained from scratch for 60 epochs at imgsz 96 on crops of VOC boxes at least 32 px on each side. Its train crops come from the scaling pool (11,153) and its val crops from the 1,000 val images (2,205). Its records carry the validator's confusion matrix (rows: true class), `top1_accuracy` and `macro_f1` computed from it (top-1 equals Ultralytics' own), and checkpoint `sha256` and split hashes as recorded. `source` paths refer to the local evaluation outputs, which are not kept.

## Regression (`regression/`)

A linear regression of fuel economy (`mpg`) on vehicle weight, fitted by ordinary least squares on the [UCI Auto MPG](https://archive.ics.uci.edu/dataset/9/auto%2Bmpg) dataset (CC BY 4.0, Quinlan 1993), and evaluated on 80 rows held out by a random split with seed 0. `holdout.csv` holds those rows' `row_id`, `weight`, `mpg`, and the model's `prediction`. `evaluations.json` records RMSE and MAE over them, with `abs_error` evidence: the quantiles and the 10 largest errors. Made on 2026-12-09.

## Regression with spread errors (`regression_diabetes/`)

A linear regression of disease progression on all 10 features of the diabetes data bundled with scikit-learn 1.7.2 (Efron, Hastie, Johnstone, and Tibshirani 2004; no download), fitted by ordinary least squares on the rows left after holding out 88 (20%) by a NumPy shuffle with seed 0. `holdout.csv` holds those rows' `row_id`, `target`, and the model's `prediction`. `evaluations.json` was made with `record_evaluation.py`: RMSE and MAE over the rows, `abs_error` evidence with the quantiles and the 10 largest errors, and a `relation_gap` of 5. Made on 2026-12-09.

## Regression with a mild tail (`regression_engel/`)

A linear regression of yearly household food expenditure (`foodexp`) on `income`, in Belgian francs, on the Engel data bundled with statsmodels 0.14.5 (Koenker and Bassett 1982; public domain; no download), fitted by ordinary least squares on the rows left after holding out 47 (20%) by a NumPy shuffle with seed 0. `holdout.csv` holds those rows' `row_id`, `income`, `foodexp`, and the model's `prediction`. `evaluations.json` was made with `record_evaluation.py`: RMSE and MAE over the rows, `abs_error` evidence with the quantiles and the 10 largest errors, and a `relation_gap` of 10. Made on 2026-12-12.

## Regressions on statsmodels datasets (`regression_statsmodels/`)

`grunfeld.csv`, `statecrime.csv`, `macrodata.csv`, `randhie.csv`: the held-out rows (`row_id`, `target`, `prediction`) of ordinary least squares fits on four datasets bundled with statsmodels 0.14.5 (all public domain; no download): `invest ~ value + capital`, `violent ~ poverty + single + urban + hs_grad + white`, `realcons ~ realgdp`, and `mdvis ~` the other nine randhie columns, each with an intercept and 20% held out by a NumPy shuffle with seed 0. Made on 2026-12-12 for `docs/validation/real-cases.md` section 5.

## Regressions for the halving-count rule (`regression_kstar/`)

`anes96.csv`, `star98.csv`, `cancer.csv`, `ccard.csv`, `heart.csv`, `fair.csv`: held-out rows (`row_id`, `target`, `prediction`) of ordinary least squares fits on six datasets bundled with statsmodels 0.14.5 (public domain; no download): `TVnews ~ age + educ + income`, `AVSALK ~ LOWINC + PERMINTE + AVYRSEXP + PTRATIO`, `cancer ~ population`, `AVGEXP ~ AGE + INCOME + INCOMESQ + OWNRENT`, `survival ~ age`, and `affairs ~ rate_marriage + age + yrs_married + children + religious + educ`, each with an intercept and 20% held out by a NumPy permutation with seed 0. Made on 2026-12-12 for `docs/validation/real-cases.md` section 5.

## COCO annotations (`coco/`)

`instances_val2017_sample.json` holds 40 images of the official COCO 2017 val annotations (`instances_val2017.json` from `annotations_trainval2017.zip`, sha256 `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`; COCO annotations are licensed CC BY 4.0). The images were drawn at random with seed 0. Every annotation of theirs, all 80 categories, and the `info` and `licenses` entries are copied unchanged. No images are kept; the tests create empty files under each `file_name`. Made on 2026-12-09.

`instances_train2017_zero_height.json` holds the two images of the official COCO 2017 train annotations (`instances_train2017.json` from the same zip, sha256 `610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d`) that have boxes of zero height, images 200365 and 550395. All 24 of their annotations, all 80 categories, and the `info` and `licenses` entries are copied unchanged. Made on 2026-12-09.

## Ultralytics segment, pose, and OBB runs (`tasks/`)

`segment.csv`, `pose.csv`, `obb.csv`: the `results.csv` of three local runs with Ultralytics 8.4.226 and torch 2.15.0 on MPS, each from pretrained weights (Ultralytics assets v8.4.0) for 40 epochs with imgsz 640, batch 4, and seed 0: yolo11n-seg on coco8-seg, yolo11n-pose on coco8-pose, and yolo11n-obb on dota8 (Ultralytics assets v0.0.0). The images and labels are not included. Real cases, section 11.
