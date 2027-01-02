# Projects we did not make

Checks the tool on public projects whose authors never had it in mind. [real-cases.md](real-cases.md) covers model zoo logs and our own runs, and [install.md](install.md) the bundled examples; neither shows how the tool reads a stranger's directory, or whether its report leads that person to the right decision.

Status: the rules below were fixed on 2027-01-02, before any project was searched for. The pilot is done ([results](#pilot-2027-01-02)). The held-out set was inspected once, at `0cfc045`, and **did not pass**: two P1 faults ([results](#held-out-set-2027-01-02)). They are fixed, and the check on 12 new projects **passed** at `ecdba4e` ([results](#new-projects-2027-01-02)). The one P2 found there is fixed too, and so are the P3 items of all three sets ([P3 fixes](#p3-fixes-2027-01-03)).

## Two sets

| Set | Projects | Use |
|---|---|---|
| Pilot | 10 | Find faults and fix them. Gives no pass or fail |
| Held out | 20 | Inspected once, after the pilot's fixes, with the commit of the tool recorded first. Decides the result |

| Kind | Pilot | Held out | Expected of the tool |
|---|---|---|---|
| Ultralytics detection | 4 | 10 | Reads the run |
| Ultralytics segment, pose, or OBB, and classification | 2 | 3 | Reads box metrics; refuses classification with its reason |
| Detectron2 or MMDetection 3.x | 2 | 4 | Reads the last box evaluation |
| YOLOv5 or YOLOv7 | 2 | 3 | Not supported: must say so, or give only values that are right |

## Choosing projects

1. Candidates are public GitHub repositories, not forks, that GitHub's code search finds by the name and place of a run file (`results.csv` with `args.yaml`, `metrics.json`, `vis_data/scalars.json`, or YOLOv5's `opt.yaml` and YOLOv7's `results.txt`).
2. Left out: this repository, the sources of the frameworks themselves, repositories already used in real-cases.md, more than one repository of an owner, repositories whose needed files exceed 300 MB, and repositories of identity documents or photos of patients. The last exclusion was added after the names of the first candidates were seen, before any file was fetched.
3. The candidates of a kind are sorted by name and shuffled with seed 20270102. The first ones fill the pilot, the next ones the held-out set. A project is replaced by the next only when it cannot be fetched or turns out to be of another kind, and the reason is recorded.
4. Run files, settings, dataset YAML files, and labels are fetched, and images where the limit allows. Nothing from a project is run, and no weights are loaded.

Files of these projects are not redistributed. Results are recorded here by number and kind, without repository names; the list with commits is kept locally.

## Answers fixed before the report is read

For each project these questions are answered from its files, by a script that shares no code with the tool and by reading, and saved before the tool is run.

| | Question |
|---|---|
| Q1 | Which run is the newest, and what are its best and last box mAP50-95 and mAP50? |
| Q2 | Can that number be trusted? Are validation images also in train, and is the validation split the one the run used? |
| Q3 | Was the metric still rising when training ended? |
| Q4 | If there are several runs, which is better, and do their settings allow saying so? |
| Q5 | What is missing that a decision would need? |

## What counts as a fault

| Priority | Fault |
|---|---|
| P1 | The report states something the files contradict, or leads to another decision than the files support; inspection stops on a normal project; a file of the project changes, or one outside it is read |
| P2 | The report says `UNKNOWN`, or nothing, about something the files hold in a form the documentation says is read; a reason that names the wrong cause |
| P3 | Wording that is correct but that a reader could take wrongly; a gap in documents or tests |

An `UNKNOWN` with its true reason is not a fault. How often it happens is recorded, because a tool that never answers would pass every other check.

## Passing

The held-out set passes when all of these hold:

- no P1;
- all 20 inspections end with exit 0, or exit 2 for a file of the project that is invalid, and a report that fits the schema;
- every file is unchanged;
- of the supported projects whose files hold a box mAP, at least 90% have it `MEASURED`.

A P1 in the held-out set is fixed, and that kind is then checked again on new projects, not on the same ones. P2 and P3 faults are recorded and do not hold up the next stage.

What a pass does not show: with no P1 in 20 projects, the share of projects that have one can still be up to 14% (one-sided 95% bound). Public repositories that keep their run files are not a random sample of research projects, and the person who fixes the answers also wrote the tool.

## Pilot (2027-01-02)

Ten projects, 2,936 files, inspected with the tool at `1113d4a` and again after the fixes. The answers were saved before the first inspection.

| No. | Kind | What the files hold | At `1113d4a` | After the fixes |
|---|---|---|---|---|
| 1 | Detection | One run, best at epoch 1 | Right | Right |
| 2 | Detection | One run, epochs counted from 0 | **No report (exit 3)** | Right |
| 3 | Detection | Four runs and three folds, three datasets with images | Values right; leaks in the folds' data missed | Right |
| 4 | Detection | Two runs on different data | Values right; pinned versions not read | Right |
| 5 | OBB | Two runs | Right | Right |
| 6 | Classification | Two runs | Refused with the right reason | Same |
| 7 | MMDetection | 50 evaluations and a test log | Right | Right |
| 8 | Detectron2 | Five folds, one evaluation each | Right for the fold it names | Same |
| 9 | YOLOv9, found by its YOLOv5 layout | One run | Refused with a wrong reason | Refused with the right reason |
| 10 | YOLOv5 | One run | Refused with a wrong reason | Refused with the right reason |

Naming each run in turn with `--run` gave 23 inspections after the fixes: 19 accuracies, all equal to the answers, and four refusals, two of classification and two of YOLOv5 code. The counts of identical images equal a separate recount for all five datasets that have images and labels. No project file changed. The accuracy was `MEASURED` in 6 of the 7 supported projects that hold one, and in 7 of 7 after the fixes.

Faults found and fixed, each with a test in `tests/test_outside_projects.py`:

| Priority | Fault |
|---|---|
| P1 | A run whose epochs count from 0 ended the inspection with an internal error |
| P2 | A dataset `path` given from the project directory was said not to exist, so 2, 4 and 4 validation images that are also in train went unreported |
| P2 | Versions pinned in a UTF-16 `requirements.txt` were said not to be there |
| P2 | YOLOv5 and YOLOv9 results were refused for a missing column, and an args.yaml that does not exist was said to name no task |
| P2 | `device: cuda` was an "unrecognized device setting" |

After the first fix, 1,600 random variants of `results.csv` and `args.yaml` were inspected for other internal errors. Negative and fractional epochs still caused them and are now refused; 2,400 new variants of the final code gave none.

Recorded (P3), fixed later ([P3 fixes](#p3-fixes-2027-01-03)):

- The duplicate finding gives one count over all splits. In project 3 a reader has to work out that 59 of 60 validation images of one dataset are also in train.
- Roboflow versions of one picture in train and val (15 of 16 validation sources in one dataset of project 3) are not reported, only identical files.
- Runs that are folds of one cross-validation are not recognized. In project 8 the report shows the newest fold, 41.0%, and that there are five runs; the folds average 37.2%.
- Project 4 gets `not_converged` and `overfitting_suspected` at once, which point a reader in opposite directions.
- MMDetection's separate test log (project 7, 63.2% on the test split) is neither read nor mentioned.

None of the ten has an `inspector.yaml` or `evaluations.json`, so no baseline comparison, deployment ranking, or saturation estimate was made on any of them. Five hold several runs, and for none of those does the report answer Q4, which run is better and whether their settings allow saying so.

## Held-out set (2027-01-02)

Twenty projects, 47,386 files, inspected once with the tool at `0cfc045`. The answers were saved, with their SHA-256, before the inspection. **The set did not pass**: three of the four conditions hold, and there are two P1 faults.

| Condition | Result |
|---|---|
| No P1 | **Two P1** |
| Exit code and schema | 20 of 20 exit 0, and every report fits the schema |
| Files unchanged | All 49,244 entries (files and folders) the same |
| Box mAP `MEASURED` where the files hold one | 17 of 17 supported projects |

| No. | Kind | What the files hold | Report |
|---|---|---|---|
| 1 | Detection | One run, three splits with images | Right |
| 2 | Detection | 490 runs of one experiment, data elsewhere | Right for the run it names |
| 3 | Detection | One run; the dataset YAML names folders that are not there | Right |
| 4 | Detection | Eight runs on several datasets | Right for the run it names |
| 5 | Detection | Seven runs; train and val are the same folder | Accuracy right; **does not say that it was measured on the training images** |
| 6 | Detection | Three runs, data elsewhere | Right |
| 7 | Detection | Three runs, 9 validation images | Accuracy right; dataset not profiled |
| 8 | Detection | One run, last epoch 16.2pp below the best | Right, with both warnings |
| 9 | Detection | Three runs of one epoch | Right |
| 10 | Detection | Six runs, the last on other data | **Shows 95.6% of `train5`; the newest by number, `train26`, has 69.0%** |
| 11 | Pose | Five runs, and seven tables of other kinds | **Shows 3.7% of a one-epoch trial; the best of the three full trainings has 65.7%.** Counts 12 runs |
| 12 | Segmentation | One run | Right |
| 13 | OBB and detection | Twelve runs in a subfolder | Accuracy right; **says that a dataset which is there does not exist** |
| 14 | Detectron2 | Four evaluations | Right |
| 15 | Detectron2 | Six folds, and a table of measurements | Right for the fold it names; **counts the table as a run** |
| 16 | Detectron2 | 25 evaluations | Right |
| 17 | MMDetection | Four evaluations | Right |
| 18 | YOLOv5 | Six runs | Refused with the right reason |
| 19 | YOLOv5 | One run | Refused with the right reason |
| 20 | YOLOv5 before `results.csv` | `results.txt` only | Finds no `results.csv`, gives no value |

What the tool reads is right. Naming each run in turn gave 565 inspections: 550 accuracies, all equal to the answers, and 15 refusals, seven of YOLOv5 and eight of tables that are not Ultralytics logs. The convergence verdict and the `below_best_epoch` warning agree with the answers in all 541 Ultralytics runs, 490 of which are of project 2. Image, label, and duplicate counts equal a separate recount for the five datasets profiled. The faults are in which run is shown and in finding its dataset.

| Priority | Fault | Projects |
|---|---|---|
| P1 | All files of a cloned or unpacked project carry nearly the same time, here within 0.5 s. The run that is last in path order is then shown as "the most recently modified", so `train5` comes before `train26`. The `multiple_runs` note asks the reader to confirm the run, but does not say that the newest cannot be told | 10, 11 |
| P1 | Every file named `results.csv` is counted as a training run. No decision rests on the count here. In a made-up project whose newest `results.csv` is such a table, however, the accuracy was `UNKNOWN` although another file held it | 11, 15 |
| P2 | A dataset `path` that counts from a subfolder, where training was started, is said not to exist. With that subfolder as the project the dataset is read | 13 |
| P2 | A dataset YAML that names one folder for both train and val is not reported when the folder cannot be found from it. Found folders give `exact_duplicate` | 5 |

Recorded (P3), fixed later ([P3 fixes](#p3-fixes-2027-01-03)):

- A dataset that is in the project, while args.yaml names it by its place on another machine, is not profiled (projects 7 and 10). That is documented, but the report's advice, "set the run's data path", does not say what to do. In project 10 it leaves unsaid that 1 of 27 validation images is also in train.
- Project 20 gets "no results.csv", not that YOLOv5's `results.txt` is unsupported.
- Folds of one cross-validation, and `not_converged` together with `overfitting_suspected`, as in the pilot (projects 15, 4, and 7).

How often the answer was `UNKNOWN`: convergence in 9 of the 17 supported projects (five with too few epochs, four Detectron2 or MMDetection logs). The dataset was profiled in 3 of the 8 projects that hold their training images, so identical images in train and val were looked for in only those three. None of the twenty has an `inspector.yaml`, `evaluations.json`, or `scaling_runs.yaml`. Ten of the supported projects hold several runs, and the report says for none of them which is better.

### Fixes

All four faults are fixed, each with tests in `tests/test_run_choice.py` or `tests/test_outside_projects.py`.

| Fault | Now |
|---|---|
| Run shown as the newest | When the file times are those of a copy, the report does not call any run the newest. It takes the highest-numbered of runs named alike, or else the longest log among the last runs of each series, and a `newest_run_unknown` warning asks for the run that is meant |
| Other tables counted as runs | A `results.csv` with no `args.yaml` beside it and none of the columns of a training log is not a run |
| Dataset of a subfolder | Relative paths are tried from every folder between the project and the file. If the profiled dataset is not the one args.yaml leads to, a `dataset_not_named_by_run` note says so |
| One folder for train and val | `same_split_path` (`ERROR`), from the dataset YAML alone |

A copy is recognized in two ways: run files less than 10 seconds apart, and an `args.yaml` less than 10 seconds from the `results.csv` of its run, since training writes the first when it starts and the second when it ends. The second was added because three pilot projects, fetched file by file, had runs 12 to 17 seconds apart and still passed for dated ones.

The fixed tool was run on the kept run files of all 30 projects, without images. The pilot gives the runs and values it gave before. In the held-out set project 10 now shows `train26` with 69.0%, project 11 a full training with 65.7% out of 5 runs, and project 15 counts 6 runs. Projects 2, 4, and 15 show another run than before, with the warning. Project 5 gets `same_split_path`. The dataset of project 13 was replaced by made-up images in its folders, and is found.

These projects were known when the faults were fixed, so this does not replace the check on new ones that the rules above ask for.

## New projects (2027-01-02)

Twelve projects of the kinds in which a P1 was found, inspected with the tool at `ecdba4e`. These rules were written down before the search, in addition to those above:

- 6 detection, 3 segmentation, pose, or OBB, and 3 Detectron2 or MMDetection projects. Each holds at least two files that the tool may take for runs, since a project with one cannot show the faults. Owners seen before are left out.
- Only run files, YAML files, and requirements and lock files are fetched (783 files, 5.4 MB), no images. So the two P2 fixes for datasets are not tested here.
- A report that says the newest run is not known is right when the files do not tell it. Calling a run the newest that the files show is not, is a P1.
- The conditions for passing are those of the held-out set.

| Condition | Result |
|---|---|
| No P1 | None |
| Exit code and schema | 12 of 12 exit 0, and every report fits the schema |
| Files unchanged | All the same |
| Box mAP `MEASURED` where the files hold one | 10 of 11, just above the 90% asked for |

| No. | Kind | What the files hold | Report, each with the `newest_run_unknown` warning but for 11 |
|---|---|---|---|
| 1 | Detection | `train5` to `train7` | `train7` |
| 2 | Detection | `train` and `train4`, with the same values | `train4` |
| 3 | Detection | Six runs named in words | One of them; the files do not tell the newest |
| 4 | Detection | `train` and `train2` | `train2` |
| 5 | Detection | Seven runs and a copy of one, epochs from 0 | `train8`. Also finds that the one dataset YAML names its test folder for all splits |
| 6 | Detection | `train`, and `train1` to `train8` | `train8` |
| 7 | Detection and pose | `detect/train`, `pose/train`, `pose/train2` | `detect/train`; the files do not tell it from `pose/train2` |
| 8 | Segmentation | 14 runs in three folders `v2` to `v4`, and five logs of the project's own Mask R-CNN code | A run of `v4` |
| 9 | Segmentation | Five folds and ten runs | The last fold; the files do not tell it from `train11` |
| 10 | Detectron2 | Four models | One of them; the files do not tell the newest |
| 11 | MMDetection | Two logs, eight folders deep | **"No training run file found"** |
| 12 | MMDetection | Three logs, the newest without a documented accuracy | The newest, `UNKNOWN` with the right reason |

In the projects where the files tell the newest run or the newest folder (1, 2, 4, 5, 6, 8, and 12) the report shows it. The dates of the commits that added the files, which the tool does not see, agree where they differ (4, 5, 6, and 8). In project 3 they put two runs later than the one shown, which nothing in the files says. Naming each run in turn gave 76 inspections. All 68 accuracies under a documented key equal the answers, as do the convergence verdict and `below_best_epoch` in all 62 Ultralytics runs. One answer, that of project 11, was corrected after it was first saved and before the tool was run.

| Priority | Fault | Project |
|---|---|---|
| P2 | Runs more than six folders below the project are not found, and the report says that there are none. The limit is not documented. It counts as P2 because the rules name a wrong reason for an `UNKNOWN` as one | 11 |

Recorded (P3), fixed later ([P3 fixes](#p3-fixes-2027-01-03)):

- Any number in a name counts as an order, also an image size (project 8) or the depth of a network (project 10), and the report says "highest-numbered" of names without a number (project 3).
- A copied run without its args.yaml counts as a run of its own (project 5), and so does the log of other code that uses column names such as `train/loss` (project 8).
- `same_split_path` shows only the last name of a path of another computer. In project 5 that is `images`, without the `test` folder above it that explains the fault.

**Fix.** The P2 is fixed, with tests in `tests/test_outside_projects.py`: the search for runs has no limit on the depth. Which directories it leaves out (hidden ones, links, and those named `images`, `weights`, `env` and the like) is now documented; none of the run files of the 42 projects lies in one. On those 42 projects the fixed tool gives the same reports as before, but for project 11. There it finds both logs and shows the newer, with the warning: an mAP50 of 53.5%, as in the last evaluation of the log, and mAP50-95 `UNKNOWN`, since the project's changed code writes it under another key. As this project was known when the fault was fixed, that is no check on new ones.

What this does not show: with no P1 in 12 projects, the share of projects that have one can still be up to 22% (one-sided 95% bound).

## P3 fixes (2027-01-03)

The items recorded as P3 above are fixed, each with tests that failed before.

| Item | Projects | Now |
|---|---|---|
| One count of identical images over all splits | Pilot 3 | The observation says how many images of each split are also in another: "59 of the 60 val images are also in train" |
| Roboflow versions of one picture in train and val | Pilot 3 | `shared_source_image`, by the file names |
| Folds of one cross-validation | Pilot 8, held out 15, new 9 | `cross_validation_fold` gives the mean and the range. Project 8 of the pilot: 37.2%, from 33.6% to 41.0%, as in the answers |
| `not_converged` together with `overfitting_suspected` | Pilot 4, held out 4 and 7 | `not_converged` says to settle the overfitting first |
| MMDetection's test log | Pilot 7 | `test_log_found` names it with its values |
| A dataset named by its place on another computer | Held out 7 and 10 | Profiled when it is the only one with the folder and file name given; otherwise the candidates are listed with what can be done |
| YOLOv5's `results.txt` | Held out 20 | Named as a format that is not supported |
| Any number read as an order, and "highest-numbered" of names without one | New 3, 8, and 10 | Only a count, a fold or a date is an order. The report no longer says so of other names |
| A copied `results.csv`, and the log of other code | New 5 and 8 | Not counted: 7 runs in project 5, 14 in project 8 |
| Only `images` shown of `test/images` | New 5 | `test/images` |

The fixed tool was run on the kept run files of the 42 projects beside the one before. The JSON reports of 26 are the same, and the others differ only in the items above. In three of them another run is shown, each time with the `newest_run_unknown` warning as before: in new 8 and 10 an image size and a network's depth no longer decide, and in held out 11 `p_w50` takes the place of a run of the same kind, also a full training. All three are the longest log of several that nothing in the files orders.

Not checked on the projects' own files, which were not kept: the test log, whose place and content were taken from MMEngine's source, the Roboflow versions, and the identical images. They are tested on made-up files. So is the dataset of project 10, whose images were replaced by made-up ones in its folders.

What is still not seen: folds whose folders are not called `fold`, versions of a picture or frames of one video without such names, and logs of other code that use `metrics/` columns.
