# Projects we did not make

Checks the tool on public projects whose authors never had it in mind. [real-cases.md](real-cases.md) covers model zoo logs and our own runs, and [install.md](install.md) the bundled examples; neither shows how the tool reads a stranger's directory, or whether its report leads that person to the right decision.

Status: the rules below were fixed on 2027-01-02, before any project was searched for. The pilot is done ([results](#pilot-2027-01-02)). The held-out set has not been inspected.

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

Recorded, not fixed (P3):

- The duplicate finding gives one count over all splits. In project 3 a reader has to work out that 59 of 60 validation images of one dataset are also in train.
- Roboflow versions of one picture in train and val (15 of 16 validation sources in one dataset of project 3) are not reported, only identical files.
- Runs that are folds of one cross-validation are not recognized. In project 8 the report shows the newest fold, 41.0%, and that there are five runs; the folds average 37.2%.
- Project 4 gets `not_converged` and `overfitting_suspected` at once, which point a reader in opposite directions.
- MMDetection's separate test log (project 7, 63.2% on the test split) is neither read nor mentioned.

None of the ten has an `inspector.yaml` or `evaluations.json`, so no baseline comparison, deployment ranking, or saturation estimate was made on any of them. Five hold several runs, and for none of those does the report answer Q4, which run is better and whether their settings allow saying so.
