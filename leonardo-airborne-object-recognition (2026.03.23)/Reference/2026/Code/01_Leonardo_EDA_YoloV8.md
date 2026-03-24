# Leonardo | EDA + YoloV8

- **작성자**: Razi
- **작성일**: N/A
- **추천수**: 0
- **Public Score**: N/A
- **원본 URL**: https://www.kaggle.com/code/zirach/leonardo-eda-yolov8

---

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">
<br>
<h1 style="font-family:verdana; font-size:26px"><center>~ Leonardo Airborne Object Recognition: YOLOv8 Baseline ~</center></h1>
<h3 style="font-family:verdana; font-size:14px; color:gray"><center>Audit-first notebook with compact EDA, YOLO-format preparation, training, and submission inference</center></h3>
<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

# Table of Contents

1. [**Introduction**](#1)
2. [**Initialization**](#2)
3. [**Exploratory Data Analysis**](#3)
4. [**Dataset Preparation**](#4)
5. [**Training**](#5)
6. [**Inference and Submission**](#6)
7. [**Notes**](#7)

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

# Introduction <a name="1"></a>

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

## Motivation

This notebook is structured to turn the Leonardo competition data into a usable modeling pipeline before training begins. The first goal is to make the dataset readable, which files matter, how the annotation table is organized, how the public test sample differs from the hidden evaluation set, and which class and image-shape imbalances are likely to matter during modeling.

That matters because airborne detection is not a clean laboratory setting. Frames vary in viewpoint, scale, sensor conditions, motion blur, and scene density. A compact audit and EDA pass therefore becomes part of the modeling work itself, because it shapes augmentation, validation, image sizing, and post-processing choices before the detector is fine-tuned.

---

## Leonardo Challenge

**Leonardo - Airborne Object Recognition Challenge** focuses on object detection across unstable, real-world airborne imagery collected under difficult operational conditions.

- **Task**: object detection over visible and infrared airborne frames
- **Metric**: PASCAL VOC 2010 mAP at IoU > 0.5
- **Submission format**: one `PredictionString` per `ImageId`, or `None 1 -1 -1 -1 -1` when nothing is detected
- **Notebook constraint**: Kaggle notebook submission, internet disabled at inference time

---

## Dataset

The competition dataset contains airborne images collected from helicopter camera feeds under varied operational conditions. The scenes mix RGB and infrared imagery, changing viewpoints, large scale shifts, occlusion, motion blur, and environmental noise. The task therefore rewards detectors that remain stable when objects are small, sparse, or visually ambiguous.

### Directory

**train/**

The training directory contains PNG images used for supervised object detection. Documentation indicates that the full training set contains about 17.7k frames. Each file is keyed by `ImageId`, so `train/<ImageId>.png` matches one or more annotation rows in `train.csv`.

**test/**

The public notebook environment exposes only a small sample of the test data for development. At submission time, Kaggle replaces that sample with the hidden evaluation set, which is much larger. The inference pipeline therefore has to be robust to a bigger mounted `test/` directory than the public preview suggests.

### Metadata

**train.csv**

The annotation table is object-level rather than image-level, so repeated `ImageId` values are expected.

1. `ImageId` identifies the image file without the `.png` suffix.
2. `class` stores one of the seven competition labels.
3. `bbox` stores `x_min y_min x_max y_max` in normalized coordinates from `0.0` to `1.0`.

### Submission

**sample_submission.csv**

The submission file contains one row per test image with columns `ImageId` and `PredictionString`. Each prediction string is a space-separated sequence of `{label} {confidence} {x_min} {y_min} {x_max} {y_max}` entries. Images with no detections must use `None 1 -1 -1 -1 -1`.

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

# Initialization <a name="2"></a>

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

## Environment

```python
import os
import platform
import sys

print("Python :", sys.version)
print("OS     :", platform.system(), platform.release())
print("CWD    :", os.getcwd())
```

```python
%pip install -q ultralytics --no-index --find-links=/kaggle/input/notebooks/packagemanager/pm-112742888-at-03-19-2026-18-31-34/
```

---

## Libraries

```python
import shutil
from pathlib import Path

import random
import numpy as np
import pandas as pd
import cv2

import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

from tqdm.auto import tqdm
from IPython.display import display

from sklearn.model_selection import train_test_split

import torch
import yaml
from ultralytics import YOLO
```

```python
print("NumPy      :", np.__version__)
print("Pandas     :", pd.__version__)
print("PyTorch    :", torch.__version__)
```

---

## Settings

`Settings` holds paths, detector hyperparameters, and lightweight EDA controls in one place.

```python
class Settings:
    # Mode ------------------------------------------------------------------
    MODE = "inference"   # "train" or "inference"
    SEED = 42

    # Competition paths -----------------------------------------------------
    _KAGGLE_BASE = Path("/kaggle/input/competitions/leonardo-airborne-object-recognition-challenge")
    _LOCAL_BASE = Path("../dataset")
    BASE = _KAGGLE_BASE if _KAGGLE_BASE.exists() else _LOCAL_BASE

    TRAIN_DIR = BASE / "train"
    TEST_DIR = BASE / "test"
    TRAIN_CSV = BASE / "train.csv"
    SAMPLE_SUB = BASE / "sample_submission.csv"

    OUTPUT_DIR = Path("/kaggle/working")
    WORK_DIR = OUTPUT_DIR / "yolo_leonardo_resume"

    AR_EDA = False
    AR_CACHE = OUTPUT_DIR / "aspect_ratio_cache.csv"

    # Model paths -----------------------------------------------------------
    WEIGHTS_PATH = Path(
        "/kaggle/input/models/ultralytics/yolov8/pytorch/default/1/yolov8m.pt"
    )
    TRAIN_RUN_NAME = "leonardo_yolov8m_stage2_960"
    BEST_MODEL_PATH = OUTPUT_DIR / TRAIN_RUN_NAME / "weights" / "best.pt"
    MODEL_INPUT_ROOT = Path("/kaggle/input")
    STAGE1_MODEL_PATH = MODEL_INPUT_ROOT / "notebooks" / "qasminumber" / "training-leonardo-v1" / "leonardo_yolov8m_baseline" / "weights" / "best.pt"
    TRAIN_MODEL_CANDIDATES = [
        STAGE1_MODEL_PATH,
        WEIGHTS_PATH,
    ]
    BEST_MODEL_CANDIDATES = [
        BEST_MODEL_PATH,
        OUTPUT_DIR / "best.pt",
        MODEL_INPUT_ROOT / "leonardo-best" / "best.pt",
    ]
    SUBMISSION_PATH = OUTPUT_DIR / "submission.csv"

    # Classes ---------------------------------------------------------------
    CLASSES = [
        "Aircraft",
        "Helicopter",
        "Drone",
        "GroundVehicle",
        "Ship",
        "Human",
        "Obstacle",
    ]
    CLASS_MAP = {label: idx for idx, label in enumerate(CLASSES)}
    INV_CLASS_MAP = {idx: label for idx, label in enumerate(CLASSES)}

    # Training --------------------------------------------------------------
    TRAIN_IMG_SIZE = 960
    TRAIN_BATCH_SIZE = 6
    EPOCHS = 12
    LR = 5e-4
    LRF = 0.05
    BACKGROUND_LABEL = "__background__"
    TRAIN_DEVICE = 0
    TRAIN_WORKERS = 4
    TRAIN_CLOSE_MOSAIC = 2
    TRAIN_COS_LR = True
    TRAIN_AMP = True
    TRAIN_DETERMINISTIC = True

    # Inference -------------------------------------------------------------
    INFER_IMG_SIZE = 960
    INFER_BATCH_SIZE = 1
    CONF_THRESH = 0.005
    IOU_THRESH = 0.55
    MAX_DET = 350
    INFER_USE_AUGMENT = False
    INFER_USE_HALF = True
    INFER_DEVICE = 0

CFG = Settings()
```

---

```python
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
```

```python
seed_everything(CFG.SEED)
```

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

# Exploratory Data Analysis <a name="3"></a>

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

## Load Metadata

```python
train_meta = pd.read_csv(CFG.TRAIN_CSV)
sample_sub = pd.read_csv(CFG.SAMPLE_SUB)
```

---

## Shape

```python
train_meta
```

```python
sample_sub
```

---

## Bounding Box

```python
bbox_cols = train_meta["bbox"].str.split(" ", expand=True).astype(float)
bbox_cols.columns = ["x_min", "y_min", "x_max", "y_max"]
train_meta = pd.concat([train_meta, bbox_cols], axis=1)

train_meta["bbox_w"] = train_meta["x_max"] - train_meta["x_min"]
train_meta["bbox_h"] = train_meta["y_max"] - train_meta["y_min"]
train_meta["bbox_area"] = train_meta["bbox_w"] * train_meta["bbox_h"]
```

```python
train_image_paths = sorted(CFG.TRAIN_DIR.glob("*.png"))
test_image_paths = sorted(CFG.TEST_DIR.glob("*.png"))
```

```python
print(f"Total annotations : {len(train_meta):,}")
print(f"Total train images : {train_meta['ImageId'].nunique():,}")
print(f"Mounted train PNGs : {len(train_image_paths):,}")
print(f"Mounted test PNGs  : {len(test_image_paths):,}")
print(f"Submission rows    : {len(sample_sub):,}")
print(f"Avg objects/image  : {len(train_meta) / train_meta['ImageId'].nunique():.2f}")
```

<div style="display:none">

#### Insights

</div>

<div style="padding: 15px 20px; border-left: 4px solid #28a745; background: #f0fff0; border-radius: 4px; max-width: 90%;">
<h3 style="color: #1a1a2a; margin-top: 0;">Insights</h3>

<p style="color: #333;">The first check confirms that the annotation table is box-level rather than image-level. That matters because class balance and object density have to be read in terms of annotations as well as unique images. The mounted `test/` count should also be treated carefully, because the public notebook preview is only a development subset and not the hidden scoring set.</p>

</div>

---

## Class Distribution

```python
class_counts = train_meta["class"].value_counts().reindex(CFG.CLASSES, fill_value=0)
total_boxes = int(class_counts.sum())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 7),)
fig.patch.set_linewidth(2)
fig.patch.set_edgecolor("black")
colors = sns.color_palette("flare", len(class_counts))

ax1.pie(
    class_counts.values,
    labels=class_counts.index,
    autopct="%1.1f%%",
    explode=[0.04] * len(class_counts),
    colors=colors,
    shadow=True,
    startangle=90,
)
ax1.set_title("Class Distribution", fontsize=13, fontweight="bold")

bars = ax2.bar(class_counts.index, class_counts.values, color=colors, width=0.7, linewidth=1.5)
ax2.set_ylabel("Bounding boxes", fontsize=12)
ax2.set_title(f"Bounding Boxes per Class (Total: {total_boxes:,})", fontsize=13, fontweight="bold")
ax2.tick_params(axis="x", rotation=35)
ax2.set_ylim(0, max(class_counts.values) * 1.15)
sns.despine(ax=ax2, trim=True, left=True)

for bar, value in zip(bars, class_counts.values):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:,}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

plt.tight_layout()
plt.show()
```

<div style="display:none">

#### Insights

</div>

<div style="padding: 15px 20px; border-left: 4px solid #28a745; background: #f0fff0; border-radius: 4px; max-width: 90%;">
<h3 style="color: #1a1a2a; margin-top: 0;">Insights</h3>

<p style="color: #333;">This view makes the box-level class imbalance legible from two angles at once. The pie chart shows how strongly the annotation mass concentrates in a few classes, while the bar chart keeps the absolute counts readable enough to see how far the tail classes fall behind. That matters because confidence calibration, augmentation benefit, and false-positive tolerance are all shaped by how unevenly the detector sees each category during training.</p>

</div>

---

## Image Ratio Distribution

```python
def aspect_ratio_class(ratio):
    if ratio > 1.05:
        return "landscape"
    if ratio < 0.95:
        return "portrait"
    return "square"


def get_aspect_ratio_info(paths, split_name):
    rows = []

    for path in tqdm(list(paths), desc=f"Aspect ratio scan [{split_name}]", leave=False):
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            width, height = img.size

        ratio = width / height
        rows.append(
            {
                "split": split_name,
                "ImageId": path.stem,
                "ratio": ratio,
                "ratio_class": aspect_ratio_class(ratio),
            }
        )

    return pd.DataFrame(rows)
```

```python
def summarize_ar_cache(ar_df, split_name):
    split_df = ar_df.loc[ar_df["split"] == split_name].copy()
    categories = (
        split_df["ratio_class"]
        .value_counts()
        .reindex(["landscape", "portrait", "square"], fill_value=0)
        .to_dict()
    )
    return categories, len(split_df)


def load_ar_cache(cache_path):
    return pd.read_csv(cache_path)


def save_ar_cache(cache_path, ar_df):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ar_df.to_csv(cache_path, index=False)
```

```python
cache_exists = CFG.AR_CACHE.exists()

if cache_exists:
    print(f"Loading aspect ratio cache from: {CFG.AR_CACHE}")
    ar_cache_df = load_ar_cache(CFG.AR_CACHE)
elif CFG.AR_EDA:
    train_ar_df = get_aspect_ratio_info(train_image_paths, "train")
    test_ar_df = get_aspect_ratio_info(test_image_paths, "test")
    ar_cache_df = pd.concat([train_ar_df, test_ar_df], ignore_index=True)
    save_ar_cache(CFG.AR_CACHE, ar_cache_df)
    print(f"Aspect ratio cache saved to: {CFG.AR_CACHE}")
else:
    ar_cache_df = None
    print('Skipping image ratio distribution because AR_EDA = False and no cache was found.')
```

```python
if ar_cache_df is not None:
    train_ar, train_ar_n = summarize_ar_cache(ar_cache_df, "train")
    test_ar, test_ar_n = summarize_ar_cache(ar_cache_df, "test")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    colors = sns.color_palette("flare", 3)

    ax1.pie(
        train_ar.values(),
        labels=[f"{k}\n({v})" for k, v in train_ar.items()],
        autopct="%1.1f%%",
        explode=[0.04, 0.04, 0.04],
        colors=colors,
        shadow=True,
        startangle=75,
    )
    ax1.set_title(f"Train Aspect Ratios ({train_ar_n:,} images)")

    ax2.pie(
        test_ar.values(),
        labels=[f"{k}\n({v})" for k, v in test_ar.items()],
        autopct="%1.1f%%",
        explode=[0.04, 0.04, 0.04],
        colors=colors,
        shadow=True,
        startangle=75,
    )
    ax2.set_title(f"Test Aspect Ratios ({test_ar_n:,} images)")

    plt.tight_layout()
    plt.show()
```

<div style="display:none">

#### Insights

</div>

<div style="padding: 15px 20px; border-left: 4px solid #28a745; background: #f0fff0; border-radius: 4px; max-width: 90%;">
<h3 style="color: #1a1a2a; margin-top: 0;">Insights</h3>

<p style="color: #333;">Aspect ratio drift matters because detection models are sensitive to resizing strategy and padding behavior. Even a simple landscape versus portrait versus square comparison can signal whether the validation scheme and image-size choice are likely to mirror the deployed inference setting. This audit is now controlled by <code>AR_EDA</code>, while an existing <code>AR_CACHE</code> file takes priority so the chart can still be rendered without rescanning every image.</p>

</div>

---

## Objects per Image

```python
objects_per_image = train_meta.groupby("ImageId").size().sort_values()

fig, ax = plt.subplots(1, 1, figsize=(10, 4))
fig.patch.set_linewidth(2)
fig.patch.set_edgecolor("black")

sns.histplot(
    objects_per_image,
    bins=min(30, objects_per_image.nunique()),
    ax=ax,
    color=sns.color_palette("flare", 5)[2],
)
ax.set_title("Objects per Image", fontsize=13, fontweight="bold")
ax.set_xlabel("Boxes in one image")
ax.set_ylabel("Image count")
sns.despine(ax=ax, trim=True, left=True)

plt.tight_layout()
plt.show()
```

```python
bbox_stats = (
    train_meta.groupby("class")[["bbox_w", "bbox_h", "bbox_area"]]
    .median()
    .reindex(CFG.CLASSES)
    .rename(columns={"bbox_w": "median_w", "bbox_h": "median_h", "bbox_area": "median_area"})
)
display(bbox_stats.round(4))
```

<div style="display:none">

#### Insights

</div>

<div style="padding: 15px 20px; border-left: 4px solid #28a745; background: #f0fff0; border-radius: 4px; max-width: 90%;">
<h3 style="color: #1a1a2a; margin-top: 0;">Insights</h3>

<p style="color: #333;">Class frequency and object density provide the fastest read on what the detector will struggle with. A long-tailed class distribution raises the risk that common classes dominate confidence calibration, while a low objects-per-image median suggests that false positives can become expensive at inference time. The median box table complements the class counts by showing whether certain categories are consistently smaller and therefore more sensitive to image size.</p>

</div>

---

## Visual Samples by Class

```python
COLOR_MAP = {
    "Aircraft": "#FF6B6B",
    "Human": "#4ECDC4",
    "GroundVehicle": "#45B7D1",
    "Drone": "#F7B801",
    "Ship": "#5C7AEA",
    "Obstacle": "#9B5DE5",
    "Helicopter": "#00BB78",
}

rng = np.random.default_rng(CFG.SEED)
n_rows = len(CFG.CLASSES)
n_cols = 4
```

```python
def draw_image_boxes(ax, image_id):
    rows = train_meta[train_meta["ImageId"] == image_id].reset_index(drop=True)
    image_path = CFG.TRAIN_DIR / f"{image_id}.png"

    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        arr = np.array(img)

    ax.imshow(arr)
    height, width = arr.shape[:2]

    for _, row in rows.iterrows():
        rect = Rectangle(
            (row["x_min"] * width, row["y_min"] * height),
            row["bbox_w"] * width,
            row["bbox_h"] * height,
            fill=False,
            linewidth=2,
            edgecolor=COLOR_MAP.get(row["class"], "#FFFFFF"),
        )
        ax.add_patch(rect)
        ax.text(
            row["x_min"] * width,
            max(0, row["y_min"] * height - 4),
            row["class"],
            color="white",
            fontsize=8,
            bbox=dict(facecolor=COLOR_MAP.get(row["class"], "#000000"), alpha=0.8, pad=1),
        )

    ax.axis("off")
    return len(rows)

def get_image_hw_ratio(image_id):
    image_path = CFG.TRAIN_DIR / f"{image_id}.png"
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        width, height = img.size
    return height / width
```

```python
picked_by_class = {}
height_ratios = []

for cls in CFG.CLASSES:
    image_ids = train_meta.loc[train_meta["class"] == cls, "ImageId"].drop_duplicates().tolist()

    if image_ids:
        sample_n = min(n_cols, len(image_ids))
        picked = rng.choice(image_ids, size=sample_n, replace=False).tolist()
        row_ratio = max(get_image_hw_ratio(image_id) for image_id in picked)
    else:
        picked = []
        row_ratio = 0.75

    picked_by_class[cls] = picked
    height_ratios.extend([0.24, row_ratio])
```

```python
fig = plt.figure(figsize=(4 * n_cols, 2.8 * sum(height_ratios)), constrained_layout=True)
grid = fig.add_gridspec(nrows=2 * n_rows, ncols=n_cols, height_ratios=height_ratios)

for row_idx, cls in enumerate(CFG.CLASSES):
    title_ax = fig.add_subplot(grid[2 * row_idx, :])
    title_ax.axis("off")
    title_ax.text(0.5, 0.30, cls, fontsize=13, fontweight="bold", ha="center", va="center")
    picked = picked_by_class[cls]

    for col_idx in range(n_cols):
        ax = fig.add_subplot(grid[2 * row_idx + 1, col_idx])

        if col_idx < len(picked):
            image_id = picked[col_idx]
            n_objects = draw_image_boxes(ax, image_id)
            ax.set_title(f"object counts: {n_objects}", fontsize=10, loc="left")
        else:
            ax.axis("off")

plt.show()
```

<div style="display:none">

#### Insights

</div>

<div style="padding: 15px 20px; border-left: 4px solid #28a745; background: #f0fff0; border-radius: 4px; max-width: 90%;">
<h3 style="color: #1a1a2a; margin-top: 0;">Insights</h3>

<p style="color: #333;">A small visual pass grounds the summary statistics in actual frames. The samples quickly reveal whether a class tends to appear large, tiny, isolated, or embedded in clutter. That kind of qualitative check is useful because normalized box statistics alone do not show how difficult the surrounding scene is for the detector.</p>

</div>

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

# Dataset Preparation <a name="4"></a>

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

## Build a YOLO Dataset

The competition training annotations store boxes in a single text field. The helper below expands those coordinates, assigns a fold-aware validation split by dominant image class, writes YOLO label files, and generates `dataset.yaml`.

The original baseline relied on symlinks for speed. That behavior is retained, and a copy fallback is used when symlink creation is unavailable in the runtime.

```python
def split_bbox_column(frame):
    bbox_cols = (
        frame["bbox"]
        .str.split(" ", expand=True)
        .astype(float)
        .rename(columns={0: "x_min", 1: "y_min", 2: "x_max", 3: "y_max"})
    )
    frame = pd.concat([frame.drop(columns=["bbox"]), bbox_cols], axis=1)
    frame["x_center"] = (frame["x_min"] + frame["x_max"]) / 2.0
    frame["y_center"] = (frame["y_min"] + frame["y_max"]) / 2.0
    frame["w"] = frame["x_max"] - frame["x_min"]
    frame["h"] = frame["y_max"] - frame["y_min"]
    frame["class_id"] = frame["class"].map(CFG.CLASS_MAP)
    return frame


def safe_link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def discover_resume_split_ids(cfg=CFG):
    if not cfg.MODEL_INPUT_ROOT.exists():
        return None

    candidates = sorted(cfg.MODEL_INPUT_ROOT.rglob("yolo_leonardo_resume"))
    for root in candidates:
        train_dir = root / "labels" / "train"
        val_dir = root / "labels" / "val"
        if not train_dir.exists() or not val_dir.exists():
            continue

        train_ids = {path.stem for path in train_dir.glob("*.txt")}
        val_ids = {path.stem for path in val_dir.glob("*.txt")}
        if train_ids and val_ids:
            return train_ids, val_ids, root

    return None


def prepare_yolo_dataset(cfg=CFG):
    print("Preparing YOLO dataset...")

    yolo_df = split_bbox_column(pd.read_csv(cfg.TRAIN_CSV))
    missing_classes = yolo_df.loc[yolo_df["class_id"].isna(), "class"].unique().tolist()
    if missing_classes:
        raise ValueError(f"Unmapped classes found: {missing_classes}")

    for split in ["train", "val"]:
        (cfg.WORK_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (cfg.WORK_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    grouped = {image_id: group for image_id, group in yolo_df.groupby("ImageId", sort=True)}
    all_image_ids = sorted(path.stem for path in cfg.TRAIN_DIR.glob("*.png"))

    image_rows = []
    negative_count = 0
    for image_id in all_image_ids:
        group = grouped.get(image_id)
        if group is None:
            dominant_class = cfg.BACKGROUND_LABEL
            negative_count += 1
        else:
            dominant_class = group["class"].value_counts().index[0]
        image_rows.append({"ImageId": image_id, "dominant_class": dominant_class})

    image_df = pd.DataFrame(image_rows)
    image_ids = image_df["ImageId"].to_numpy()

    resume_split = discover_resume_split_ids(cfg)
    if resume_split is not None:
        train_ids, val_ids, split_root = resume_split
        train_ids = set(train_ids) & set(image_ids)
        val_ids = set(val_ids) & set(image_ids)
        print(f"Using discovered resume split from: {split_root}")
    elif len(image_df) <= 1:
        train_ids = set(image_ids.tolist())
        val_ids = set()
    else:
        train_frame, val_frame = train_test_split(
            image_df,
            test_size=0.15,
            random_state=cfg.SEED,
            stratify=image_df["dominant_class"],
        )
        train_ids = set(train_frame["ImageId"].tolist())
        val_ids = set(val_frame["ImageId"].tolist())

    for image_id in tqdm(all_image_ids, total=len(all_image_ids), desc="Images"):
        group = grouped.get(image_id)
        split = "val" if image_id in val_ids else "train"
        src_img = cfg.TRAIN_DIR / f"{image_id}.png"
        dst_img = cfg.WORK_DIR / "images" / split / f"{image_id}.png"
        label_path = cfg.WORK_DIR / "labels" / split / f"{image_id}.txt"

        if src_img.exists():
            safe_link_or_copy(src_img, dst_img)

        with label_path.open("w", encoding="utf-8") as f:
            if group is not None:
                for _, row in group.iterrows():
                    f.write(
                        f"{int(row['class_id'])} "
                        f"{row['x_center']:.6f} {row['y_center']:.6f} "
                        f"{row['w']:.6f} {row['h']:.6f}\n"
                    )

    yaml_payload = {
        "path": str(cfg.WORK_DIR),
        "train": "images/train",
        "val": "images/val",
        "nc": len(cfg.CLASSES),
        "names": cfg.CLASSES,
    }

    dataset_yaml = cfg.WORK_DIR / "dataset.yaml"
    with dataset_yaml.open("w", encoding="utf-8") as f:
        yaml.dump(yaml_payload, f, sort_keys=False)

    print(f"dataset.yaml saved to: {dataset_yaml}")
    print(f"Train images: {len(train_ids)}")
    print(f"Val images  : {len(val_ids)}")
    print(f"Negative images: {negative_count}")

    return yolo_df
```

---

## Execution

Dataset preparation runs automatically when `MODE = "train"`. In `inference` mode, this section is skipped.

```python
if CFG.MODE == "train":
    yolo_df = prepare_yolo_dataset()
    display(yolo_df.head())
else:
    print('Skipping dataset preparation because MODE = "inference".')
```

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

# Training <a name="5"></a>

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

## Fine-tune YOLOv8

This section follows the original baseline training recipe. Training starts from `yolov8m.pt`, uses the generated dataset, and saves the best checkpoint under `/kaggle/working/leonardo_yolo/weights/best.pt`.

```python
def resolve_train_model_path(cfg=CFG):
    for path in cfg.TRAIN_MODEL_CANDIDATES:
        if path.exists():
            return path

    if cfg.MODEL_INPUT_ROOT.exists():
        matches = [path for path in cfg.MODEL_INPUT_ROOT.rglob("best.pt") if "baseline" in str(path).lower()]
        if matches:
            matches = sorted(matches)
            print(f"Using discovered stage-1 checkpoint: {matches[0]}")
            return matches[0]

    raise FileNotFoundError(
        "No stage-1 training checkpoint found. Attach the baseline best.pt under /kaggle/input or update TRAIN_MODEL_CANDIDATES."
    )


def train_model(cfg=CFG):
    dataset_yaml = cfg.WORK_DIR / "dataset.yaml"
    if not dataset_yaml.exists():
        raise FileNotFoundError(
            f"{dataset_yaml} not found. Run the dataset preparation cell first."
        )

    train_model_path = resolve_train_model_path(cfg)
    print("Initializing YOLO training...")
    print(f"Using training checkpoint: {train_model_path}")
    model = YOLO(str(train_model_path))

    results = model.train(
        data=str(dataset_yaml),
        epochs=cfg.EPOCHS,
        imgsz=cfg.TRAIN_IMG_SIZE,
        batch=cfg.TRAIN_BATCH_SIZE,
        optimizer="AdamW",
        lr0=cfg.LR,
        lrf=cfg.LRF,
        project=str(cfg.OUTPUT_DIR),
        name=cfg.TRAIN_RUN_NAME,
        exist_ok=True,
        seed=cfg.SEED,
        deterministic=cfg.TRAIN_DETERMINISTIC,
        workers=cfg.TRAIN_WORKERS,
        cos_lr=cfg.TRAIN_COS_LR,
        close_mosaic=cfg.TRAIN_CLOSE_MOSAIC,
        amp=cfg.TRAIN_AMP,
        device=cfg.TRAIN_DEVICE,
    )

    print(f"Training complete. Best weights: {cfg.BEST_MODEL_PATH}")
    return results
```

```python
if CFG.MODE == "train":
    train_results = train_model()
else:
    print('Skipping training because MODE = "inference".')
```

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

# Inference and Submission <a name="6"></a>

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

## Batched Inference

The inference stage loads the checkpoint referenced by `BEST_MODEL_PATH`, processes test images in batches, and writes a competition-ready `submission.csv`.

Inference is configured with the same main detection thresholds used in `training-training-pipeline.ipynb`, namely `imgsz=640`, `conf=0.05`, `iou=0.5`, and `MAX_DET=300`.

```python
def resolve_best_model_path(cfg=CFG):
    for path in cfg.BEST_MODEL_CANDIDATES:
        if path.exists():
            return path

    if cfg.MODEL_INPUT_ROOT.exists():
        matches = sorted(cfg.MODEL_INPUT_ROOT.rglob("best.pt"))
        if matches:
            print(f"Using discovered checkpoint: {matches[0]}")
            return matches[0]

    raise FileNotFoundError(
        "No best.pt checkpoint found. Place it under /kaggle/working, attach it under /kaggle/input, "
        "or update BEST_MODEL_CANDIDATES."
    )


def format_prediction_string(result, cfg=CFG):
    pred_strings = []

    for box in result.boxes:
        coords = box.xyxyn[0].detach().cpu().numpy()
        conf = float(box.conf[0].detach().cpu().numpy())
        cls_id = int(box.cls[0].detach().cpu().numpy())
        label = cfg.INV_CLASS_MAP.get(cls_id, "Obstacle")
        x_min, y_min, x_max, y_max = [float(min(1.0, max(0.0, v))) for v in coords]
        pred_strings.append(
            f"{label} {conf:.5f} {x_min:.6f} {y_min:.6f} {x_max:.6f} {y_max:.6f}"
        )

    return " ".join(pred_strings) if pred_strings else "None 1 -1 -1 -1 -1"
```

```python
def generate_submission(cfg=CFG, save_path=None):
    best_model_path = resolve_best_model_path(cfg)

    print("Loading model for batched inference...")
    print(f"Using checkpoint: {best_model_path}")
    model = YOLO(str(best_model_path))
    model.fuse()

    sample_sub = pd.read_csv(cfg.SAMPLE_SUB)
    image_ids = sample_sub["ImageId"].tolist()
    image_paths = [cfg.TEST_DIR / f"{image_id}.png" for image_id in image_ids]

    submission_rows = []

    for start in tqdm(
        range(0, len(image_paths), cfg.INFER_BATCH_SIZE),
        desc="Batched inference",
    ):
        batch_paths = image_paths[start:start + cfg.INFER_BATCH_SIZE]
        batch_ids = image_ids[start:start + cfg.INFER_BATCH_SIZE]

        valid_paths = [path for path in batch_paths if path.exists()]
        preds_by_id = {
            image_id: "None 1 -1 -1 -1 -1" for image_id in batch_ids
        }

        if valid_paths:
            results = model.predict(
                source=[str(path) for path in valid_paths],
                imgsz=cfg.INFER_IMG_SIZE,
                conf=cfg.CONF_THRESH,
                iou=cfg.IOU_THRESH,
                max_det=cfg.MAX_DET,
                augment=cfg.INFER_USE_AUGMENT,
                half=cfg.INFER_USE_HALF and torch.cuda.is_available(),
                verbose=False,
                device=cfg.INFER_DEVICE if torch.cuda.is_available() else "cpu",
            )

            for path, result in zip(valid_paths, results):
                preds_by_id[path.stem] = format_prediction_string(result, cfg=cfg)

        for image_id in batch_ids:
            submission_rows.append(
                {
                    "ImageId": image_id,
                    "PredictionString": preds_by_id[image_id],
                }
            )

    submission_df = pd.DataFrame(submission_rows)
    output_path = Path(save_path) if save_path is not None else cfg.SUBMISSION_PATH
    submission_df.to_csv(output_path, index=False)

    print(f"submission.csv saved to: {output_path}")
    print("Shape:", submission_df.shape)

    return submission_df
```

---

## Execution

Submission generation runs automatically when `MODE = "inference"`. In `train` mode, this section is skipped.

```python
if CFG.MODE == "inference":
    submission = generate_submission()
    display(submission.head())
else:
    print('Skipping submission generation because MODE = "train".')
```

---

## Prediction Preview

A small qualitative pass can be helpful before the notebook closes. The helper below samples a few images, draws predicted boxes, and shows the confidence labels directly on the frames.

```python
def visualize_predictions(model, image_paths, n=4, cfg=CFG):
    if not image_paths:
        print("No images available for prediction preview.")
        return

    sample_n = min(n, len(image_paths))
    sample_paths = random.sample(list(image_paths), sample_n)

    fig, axes = plt.subplots(1, sample_n, figsize=(4.5 * sample_n, 5))
    axes = np.atleast_1d(axes)

    for i, path in enumerate(sample_paths):
        result = model.predict(
            source=str(path),
            imgsz=cfg.INFER_IMG_SIZE,
            conf=cfg.CONF_THRESH,
            iou=cfg.IOU_THRESH,
            max_det=cfg.MAX_DET,
            augment=cfg.INFER_USE_AUGMENT,
            half=cfg.INFER_USE_HALF and torch.cuda.is_available(),
            verbose=False,
            device=cfg.INFER_DEVICE if torch.cuda.is_available() else "cpu",
        )[0]

        img = cv2.imread(str(path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].detach().cpu().numpy()
            conf = float(box.conf[0].detach().cpu().numpy())
            cls_id = int(box.cls[0].detach().cpu().numpy())
            label = cfg.INV_CLASS_MAP.get(cls_id, "UNK")

            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(
                img,
                f"{label} {conf:.2f}",
                (int(x1), max(12, int(y1) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        axes[i].imshow(img)
        axes[i].set_title(Path(path).name)
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()
```

```python
preview_paths = sorted(CFG.TEST_DIR.glob("*.png"))

try:
    preview_model_path = resolve_best_model_path(CFG)
except FileNotFoundError:
    preview_model_path = None

if preview_model_path is not None and preview_paths:
    preview_model = YOLO(str(preview_model_path))
    visualize_predictions(preview_model, preview_paths, n=min(4, len(preview_paths)))
else:
    print("Skipping prediction preview because checkpoint or preview images are unavailable.")
```

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

# Notes <a name="7"></a>

<hr style="border: 0; border-top: 2px solid #4C8B8B; margin-top: 10px; width: 100%; max-width: 100%; box-sizing: border-box;">

The notebook keeps the full baseline workflow in one place, so audit, EDA, preparation, training, and inference can run from a single document. The execution order is controlled by `MODE`, which keeps the notebook simpler than a multi-toggle setup and makes the intended path easier to follow in Kaggle.

A few practical assumptions still matter. The `bbox` values are treated as already normalized, which matches the competition submission format. The public `test/` directory is only a preview sample, so EDA observations on test distribution should not be treated as final properties of the hidden scoring set. The training profile is now aligned to the discovered stage-2 run (`960`, `batch=6`, `epochs=12`, `AdamW`, `lr0=5e-4`, reduced augmentations, negatives included, and a preferred resume split when an attached `yolo_leonardo_resume` artifact is available). In inference mode, the notebook prioritizes a stronger external `best.pt` when present, searches common Kaggle checkpoint locations, and uses the class order confirmed by the stage-2 training dataset (`Aircraft`, `Helicopter`, `Drone`, `GroundVehicle`, `Ship`, `Human`, `Obstacle`) together with the high-recall inference settings from the stronger submission notebook.

---

## 댓글

수집 불가 (Kaggle 공식 API가 댓글 조회를 미지원)
