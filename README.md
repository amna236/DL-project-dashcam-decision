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
| Ahlam Amjad (Member) | F2024AI012 | [ahlm01] (https://github.com/ahlm01) |
| Fatir Irfan (Member) | F2024AI049 | https://github.com/fatir17866 |

## Objectives
1. Evaluate pretrained COCO YOLOv8s on the test split as the baseline (precision, recall, mAP50, mAP50-95 per class).
2. Fine-tune YOLOv8s and improve test mAP50 by at least 10 percentage points, with day and night reported separately.
3. Add ByteTrack and the rule-based decision layer, and reach at least 80% advisory accuracy on 100 manually labelled video segments at 15 FPS or more on our laptop GPU.

## Dataset
[BDD100K](https://bdd-data.berkeley.edu): 1280x720 dashcam images with labelled boxes. See the dataset's own licence for terms of use. The images are not stored in this repository.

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
tensorboard --logdir runs/week2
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

## Folders
| Folder | Purpose |
|---|---|
| `data/` | Split files. The dataset itself is ignored by git |
| `notebooks/` | `01_eda_baseline.ipynb` |
| `src/` | Data preparation, models, training, evaluation |
| `models/` | Saved models (ignored by git) |
| `reports/` | Results and figures |
| `app/` | Web app (Week 4) |
