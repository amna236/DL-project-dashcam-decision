# Interpretable Dashcam Driving Advisory
**Fine-Tuned YOLOv8s with ByteTrack and a Rule-Based Decision Layer on BDD100K**

AI335L Deep Learning semester project. Instructor: M. Haseeb

## Problem
Recent driving-perception papers either detect objects without tracking them or making a decision, or they warn without giving a reason, and few report results at night. This project detects people, cars, trucks and traffic lights in dashcam video, tracks them, and shows an advisory (STOP, SLOW DOWN, MAINTAIN or SPEED UP) with its reason. It is a simulation and must not be used for real driving.

## Team
| Name | Roll number | GitHub |
|---|---|---|
| Amna Imran (Team leader) | F2024AI002 | [amna236](https://github.com/amna236) |
| Zoya Umar (Member) | F2024AI030 | https://github.com/zoyaumar-06 |
| Ahlam Amjad (Member) | F2024AI012 | (https://github.com/ahlm01) |
| Fatir Irfan (Member) | F2024AI049 | https://github.com/fatir17866 |

## Objectives
1. Evaluate pretrained COCO YOLOv8s on the test split as the baseline (precision, recall, mAP50, mAP50-95 per class).
2. Fine-tune YOLOv8s and improve test mAP50 by at least 10 percentage points, with day and night reported separately.
3. Add ByteTrack and the rule-based decision layer, and reach at least 80% advisory accuracy on 100 manually labelled video segments at 15 FPS or more on our laptop GPU.

## Dataset
[BDD100K](https://bdd-data.berkeley.edu): 1280x720 dashcam images with labelled boxes. See the dataset's own licence for terms of use. The full image set is not stored in this repository. `data/sample/` has 30 test images with their labels.

We use a 12,000-image subset and 4 classes. Test images come from the official test folder, and validation is created from official train.

| Set | Images | Share | Object crops |
|---|---|---|---|
| Train | 8,400 | 70% | 27,469 |
| Validation | 1,800 | 15% | 5,918 |
| Test | 1,800 | 15% | 5,868 |

The split is stratified, uses seed 42, and is saved in `data/splits/`.

## How to run
```
pip install -r requirements.txt
powershell -File scripts/download_bdd100k.ps1        # labels
powershell -File scripts/download_images_100k.ps1    # images
python src/prepare_data.py                           # index, split, crops, YOLO labels
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_baseline.ipynb
python src/eval_detector.py yolov8s.pt --split test --name coco_baseline
python src/week3.py tune ablation                    # Week 3 tuning and ablation
jupyter nbconvert --to notebook --execute --inplace notebooks/02_proposed_model.ipynb
python src/train_yolo.py                             # fine-tune YOLOv8s
tensorboard --logdir runs
```
Unzip the downloads so that images are in `data/raw/bdd100k/images/100k/{train,val,test}` and labels are in `data/raw/bdd100k/labels/100k/{train,val,test}`. Set `BDD_ROOT` if the dataset is stored somewhere else.

All training runs on our laptop (NVIDIA RTX A1000, 4 GB).

## Week 2 results (test set)
**Object classifier baselines.** Precision, recall and F1 are macro averages.

| Model | Accuracy | Precision | Recall | F1-score | Training time |
|---|---|---|---|---|---|
| Baseline 1: Random Forest | 0.835 | 0.789 | 0.756 | 0.761 | 23 s |
| Baseline 2: Simple CNN | 0.809 | 0.741 | 0.812 | **0.770** | 2.6 min |

**Detector baseline.** YOLOv8s with its original COCO weights, not yet trained on our data.

| Condition | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| All | 0.546 | 0.396 | 0.401 | 0.228 |
| Daytime | 0.601 | 0.430 | 0.442 | 0.255 |
| Night | 0.449 | 0.326 | 0.318 | 0.171 |

## Week 3 results (object classifier)
**Proposed model:** EfficientNet-B0, pretrained on ImageNet and fine-tuned with low-light augmentation. Same split and metrics as Week 2. Tuning and ablation use validation data only.

| Model (test set) | Accuracy | Precision | Recall | F1-score | Params | Time |
|---|---|---|---|---|---|---|
| Baseline 1: Random Forest | 0.835 | 0.789 | 0.756 | 0.761 | - | 23 s |
| Baseline 2: Simple CNN | 0.809 | 0.741 | 0.812 | 0.770 | 8.4 M | 2.6 min |
| Proposed model (3 seeds) | 0.910 ± 0.013 | 0.869 ± 0.016 | 0.923 ± 0.007 | 0.891 ± 0.014 | 4.0 M | 5.2 min |

![Baselines and proposed model](reports/figures/w3_comparison.png)

**Hyperparameter tuning (Optuna, validation macro F1)**

| Run | Learning rate | Batch size | Optimizer | Dropout | Epochs | Val F1 |
|---|---|---|---|---|---|---|
| 1 | 0.000199 | 32 | Adam | 0.2 | 6 | 0.904 |
| 2 | 0.000062 | 32 | Adam | 0.5 | 6 | 0.883 |
| 3 | 0.001078 | 32 | AdamW | 0.4 | 6 | 0.899 |
| 4 | 0.000246 | 64 | AdamW | 0.3 | 6 | 0.911 |
| 5 | 0.000269 | 32 | AdamW | 0.2 | 6 | 0.900 |
| 6 | 0.000470 | 32 | AdamW | 0.5 | 6 | 0.908 |
| 7 | 0.000154 | 64 | Adam | 0.3 | 6 | 0.902 |
| 8 | 0.000057 | 32 | Adam | 0.4 | 6 | 0.882 |
| Best (final, 3 seeds) | 0.000246 | 64 | AdamW | 0.3 | 7/6/7 | 0.893 |

**Ablation (validation macro F1, 3 seeds)**

| Configuration | Transfer learning | Augmentation | Dropout | F1-score |
|---|---|---|---|---|
| A. Baseline CNN | No | No | Yes (0.3) | 0.768 ± 0.006 |
| B. EfficientNet-B0 from scratch | No | No | No | 0.783 ± 0.017 |
| C. + Transfer learning | Yes | No | No | 0.887 ± 0.013 |
| D. + Augmentation | Yes | Yes | No | 0.897 ± 0.006 |
| E. Full model (+ Dropout) | Yes | Yes | Yes (0.3) | 0.893 ± 0.010 |

Transfer learning gives the largest gain (10.4 points). Dropout did not help.

## Week 4 results (tracking, advisory and app)
**Detector, test split.** Fine-tuning YOLOv8s on our training set.

| Condition | mAP50 COCO | mAP50 fine-tuned | Gain (points) |
|---|---|---|---|
| All | 0.401 | 0.588 | +18.7 |
| Daytime | 0.442 | 0.603 | +16.2 |
| Night | 0.318 | 0.559 | +24.1 |

**Traffic light colour.** A small CNN reads lit lights with 86.9% accuracy on test crops, against 76.0% for the earlier HSV rule.

**Full system.** YOLOv8s, ByteTrack, the light-colour CNN, an optical-flow check of whether our own car is moving, the rules in `src/rules.py`, and smoothing over time (`src/smoothing.py`). Every advisory shows the rule that caused it.

**Advisory accuracy.** Each test uses 4-second segments with one of the four advisories as label. A segment counts as correct when the advisory shown for most of its frames matches the label. The rules were tuned on the 100 segments of round 1 (49% before tuning, 72% in cross-validation), frozen, and then tested four times on new videos.

| Test of the frozen rules | Segments | Correct | Car stopped: STOP, otherwise SLOW DOWN |
|---|---|---|---|
| Round 2 | 100 | 58% | 54% |
| Round 3 | 100 | 39% | 35% |
| Round 4 | 100 | 42% | 42% |
| Round 5 | 100 | 55% | 50% |
| **All four (final result)** | **400** | **48.5%** | **45%** |

The 95% interval for the final result is about 44% to 53%. Day segments scored 52.5% and night segments 42.6%.

| Label, all four tests | Correct |
|---|---|
| STOP | 93 of 118 |
| SLOW DOWN | 91 of 122 |
| MAINTAIN | 9 of 116 |
| SPEED UP | 1 of 44 |

**How the labels were made.** In rounds 2 and 3 one member labelled each segment. After round 3 we saw that open roads were labelled differently from round to round, so we wrote a guide for unclear cases (`src/segments_round4.py`). In rounds 4 and 5 every segment got two labels, and the pair settled the differences before seeing the system's output. Two members agreed on 68 of 100 segments in round 4 (Scott's pi 0.57). A first set of label files for round 4 was not used, because the four files had identical labels and notes and so were not independent; the members then labelled again. In round 5 they agreed on 75 of 100 (0.64). The members labelled round 5 by hand too; their files were not direct downloads from the labelling page (`reports/round5/label_files.txt`). Without round 5 the rules score 46.3% on 300 segments.

**Other versions we tried.** Each was frozen before its test and compared with the rules on the same segments.

| Version | Round 3 | Round 4 | Round 5 |
|---|---|---|---|
| **Rules (in the app)** | **39%** | **42%** | **55%** |
| Learned model on road signals (`src/decision_model.py`) | 37% | | |
| Rules from the labelling guide (`src/guide_rules.py`) | | 49% | 44% |
| Road signals and whole-scene network (`src/scene_decision.py`) | | | 39% |

None was clearly better. Over rounds 4 and 5 the guide rules were right on 93 of 200 segments and the first rules on 97. We kept the first rules because they are the simplest and the most tested. This choice was made after seeing all results.

**Speed** on the 50 round 2 videos: 26.9 FPS on average, and 11.9 FPS for the slowest 5% of frames.

**Against the objectives:** the detector target (at least +10 points of mAP50) was met. The average speed is above 15 FPS, although the slowest frames are below it. The 80% advisory accuracy target was **not met**.

**Limitations**
- The system is too cautious. It said SLOW DOWN on 84 of the 116 segments labelled MAINTAIN and on 34 of the 44 labelled SPEED UP.
- The lead over the simple stopped-or-moving check is small, about 3 points.
- Two people following the same guide agreed on 68% of segments, so 80% was a demanding target for these labels.
- Labelling changed between rounds, so scores of different rounds are not directly comparable.

**Run the app and the evaluation**
```
python src/light_classifier.py prepare               # then: train, test
streamlit run app/app.py --server.address localhost  # uses the trained models in models/
python scripts/download_bdd_videos.py 50 43 bdd_test2 bdd_test
python src/segments_round2.py                        # cuts the segments to label
python src/run_videos.py round2
python src/eval_advisory.py system round2
python src/eval_advisory.py score round2             # after the labels are in data/labelling_round2/labels/
python src/rules_summary.py                          # all four tests of the rules
```
Videos and label files are not stored in this repository. The frozen rules are recorded in `reports/round2/`. The frozen code and results of the other versions are in `reports/round3/`, `reports/round4/` and `reports/round5/`.

## Web version
The app can also run on Streamlit Community Cloud, which has no GPU. There the four demo clips show results that were computed earlier on our laptop (`app/saved/`, made by `scripts/save_demo_results.py`), and an uploaded clip is analysed live but slowly, up to 10 seconds of it. `app/requirements.txt` and `packages.txt` are for this server. The speed of 26.9 FPS was measured on the laptop GPU.

## Folders
| Folder | Purpose |
|---|---|
| `data/` | Split files. The dataset itself is ignored by git |
| `notebooks/` | `01_eda_baseline.ipynb`, `02_proposed_model.ipynb` |
| `src/` | Data preparation, models, training, evaluation |
| `models/` | Trained models (the COCO YOLOv8s weights download themselves) |
| `reports/` | Results and figures |
| `app/` | Web app |
| `scripts/` | Downloading the dataset and videos |
| `tests/` | Tests of the decision rules |
