"""
ISIC2019 Dataset Loader
========================
Loads the ISIC 2019 skin lesion classification dataset.

Dataset:
    ISIC 2019: Skin Lesion Analysis Towards Melanoma Detection
    https://challenge.isic-archive.com/data/#2019
    8 classes: MEL, NV, BCC, AK, BKL, DF, VASC, SCC
    ~25,000 dermoscopy images.

Download Instructions:
    1. Register at https://challenge.isic-archive.com
    2. Download ISIC_2019_Training_Input.zip and ISIC_2019_Training_GroundTruth.csv
    3. Extract to data/isic2019/images/ and data/isic2019/ground_truth.csv
"""

import os
from typing import List, Optional, Tuple

import pandas as pd
from PIL import Image


ISIC2019_CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def load_isic2019(
    images_dir: str,
    labels_csv: Optional[str] = None,
    max_samples: Optional[int] = None,
    class_filter: Optional[List[str]] = None,
) -> Tuple[List[Image.Image], List[int]]:
    """Load ISIC2019 images and labels.

    Args:
        images_dir: Path to directory containing .jpg images.
        labels_csv: Path to ground truth CSV file (columns: image, MEL, NV, ...).
            If None, returns empty label list (unlabeled inference mode).
        max_samples: Maximum number of samples to load.
        class_filter: List of class names to include (e.g., ['MEL', 'NV']).

    Returns:
        Tuple of (images, labels). Labels are integer class indices (0-7).
        If labels_csv is None, labels list is empty.

    Raises:
        FileNotFoundError: If images_dir doesn't exist.
        ValueError: If labels CSV is malformed.
    """
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(
            f"ISIC2019 images directory not found: {images_dir}\n"
            "Please download the dataset from https://challenge.isic-archive.com"
        )

    image_files = sorted([
        f for f in os.listdir(images_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    if max_samples:
        image_files = image_files[:max_samples]

    images = []
    labels = []

    # Load labels if CSV provided
    label_map = {}
    if labels_csv and os.path.exists(labels_csv):
        df = pd.read_csv(labels_csv)
        class_cols = [c for c in ISIC2019_CLASSES if c in df.columns]

        if class_filter:
            class_cols = [c for c in class_cols if c in class_filter]

        for _, row in df.iterrows():
            img_name = str(row.get("image", ""))
            one_hot = [int(row.get(c, 0)) for c in class_cols]
            if sum(one_hot) > 0:
                label_idx = one_hot.index(1)
                label_map[img_name] = label_idx

    for fname in image_files:
        img_path = os.path.join(images_dir, fname)
        try:
            img = Image.open(img_path).convert("RGB")
            images.append(img)

            if label_map:
                img_id = os.path.splitext(fname)[0]
                labels.append(label_map.get(img_id, -1))
        except Exception as e:
            print(f"Warning: Could not load {img_path}: {e}")
            continue

    return images, labels
