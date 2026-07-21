"""Custom dataset loader for arbitrary image folders."""
import os
from typing import List, Optional, Tuple
from PIL import Image


def load_custom_folder(
    images_dir: str,
    class_map: Optional[dict] = None,
    max_samples: Optional[int] = None,
    extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
) -> Tuple[List[Image.Image], List[int]]:
    """Load images from a folder, optionally using subdirectory names as classes.

    Folder structure supported:
        images_dir/
            class_a/img1.jpg
            class_b/img2.jpg
        OR flat:
            images_dir/img1.jpg
            images_dir/img2.jpg

    Args:
        images_dir: Root directory to scan for images.
        class_map: Optional dict mapping subdirectory names to int class indices.
            If None and subdirectories exist, auto-assigns indices alphabetically.
        max_samples: Maximum number of samples to load.
        extensions: Tuple of file extensions to include.

    Returns:
        Tuple of (images, labels). Labels are -1 if no class info available.
    """
    images = []
    labels = []

    # Check if directory has subdirectories (structured dataset)
    subdirs = [
        d for d in os.listdir(images_dir)
        if os.path.isdir(os.path.join(images_dir, d))
    ]

    if subdirs:
        # Structured: use subdirectory names as classes
        if class_map is None:
            class_map = {name: idx for idx, name in enumerate(sorted(subdirs))}

        for subdir, class_idx in class_map.items():
            subdir_path = os.path.join(images_dir, subdir)
            if not os.path.isdir(subdir_path):
                continue
            for fname in os.listdir(subdir_path):
                if fname.lower().endswith(extensions):
                    img_path = os.path.join(subdir_path, fname)
                    try:
                        images.append(Image.open(img_path).convert("RGB"))
                        labels.append(class_idx)
                    except Exception:
                        pass
                    if max_samples and len(images) >= max_samples:
                        break
    else:
        # Flat: all files in the directory
        for fname in os.listdir(images_dir):
            if fname.lower().endswith(extensions):
                img_path = os.path.join(images_dir, fname)
                try:
                    images.append(Image.open(img_path).convert("RGB"))
                    labels.append(-1)
                except Exception:
                    pass
                if max_samples and len(images) >= max_samples:
                    break

    return images, labels
