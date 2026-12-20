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

## Folders
| Folder | Purpose |
|---|---|
| `data/` | Split files. The dataset itself is ignored by git |
| `notebooks/` | `01_eda_baseline.ipynb`, `02_proposed_model.ipynb` |
| `src/` | Data preparation, models, training, evaluation |
| `models/` | Saved models (ignored by git) |
| `reports/` | Results and figures |
| `app/` | Web app (Week 4) |
