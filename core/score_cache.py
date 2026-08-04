"""
Score Cache — Disk-backed Cache for MR Scoring Results
=======================================================
Caches (u_score, i_score) per (model_hash, image_hash, mr_name) to disk
so repeated experiment runs on the same model+dataset are near-instant.

**Default behaviour**: The cache is DISABLED by default in all experiment
scripts. Every fresh command invocation computes scores from scratch, ensuring
independently reproducible results across runs.  Pass ``--use-cache`` to any
experiment script to activate disk-based caching for faster iteration.

On the first cached run, scores are computed normally and saved.
On subsequent cached runs with the same model + dataset, scores are loaded
from disk instead of being recomputed.

The cache is automatically invalidated when the model checkpoint changes
(detected by hashing the model state_dict).

Usage:
    from core.score_cache import ScoreCache

    # disabled (default — fresh computation every run)
    cache = ScoreCache("./results/score_cache", model, enabled=False)

    # enabled (pass --use-cache to experiment scripts)
    cache = ScoreCache("./results/score_cache", model, enabled=True)
    u, i = cache.get("image_001_hash", "Rotation")
    if u is None:
        u, i = compute_scores(...)
        cache.set("image_001_hash", "Rotation", u, i)
    cache.save()
"""

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _hash_model(model: nn.Module) -> str:
    """Compute a short hash of model parameters to detect checkpoint changes."""
    hasher = hashlib.md5()
    for name, param in sorted(model.state_dict().items()):
        hasher.update(name.encode())
        # Hash first 256 values of each parameter tensor for speed
        data = param.detach().cpu().numpy().flatten()[:256]
        hasher.update(data.tobytes())
    return hasher.hexdigest()[:16]


def _hash_image(image) -> str:
    """Compute a short hash of a PIL image."""
    import io
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return hashlib.md5(buf.getvalue()).hexdigest()[:16]


class ScoreCache:
    """Disk-backed cache for (u_score, i_score) per image-MR pair.

    The cache file is stored as a JSON file at:
        {cache_dir}/scores_{model_hash}.json

    A different model checkpoint creates a separate cache file automatically,
    so checkpoint comparisons don't cross-contaminate.

    **Disabled by default** — experiment scripts require ``--use-cache`` to
    activate caching.  When disabled the cache is a transparent no-op:
    ``get()`` always returns ``(None, None)`` and ``set()``/``save()`` are
    no-ops, so every run freshly computes all scores for reproducibility.

    Args:
        cache_dir: Directory to store cache files.
        model: The PyTorch model being used (used to compute model hash).
        enabled: If False (default in experiment scripts), the cache is a
            no-op — all scores are recomputed on every run.
    """

    def __init__(
        self,
        cache_dir: str = "./results/score_cache",
        model: Optional[nn.Module] = None,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self._dirty = False

        if not enabled:
            self._data: Dict = {}
            self._cache_path: Optional[Path] = None
            return

        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        # Compute model hash
        self._model_hash = _hash_model(model) if model is not None else "nohash"
        self._cache_path = self._cache_dir / f"scores_{self._model_hash}.json"

        # Load existing cache
        if self._cache_path.exists():
            try:
                with open(self._cache_path) as f:
                    self._data = json.load(f)
                logger.info(
                    f"Score cache loaded: {len(self._data)} entries "
                    f"({self._cache_path.name})"
                )
            except Exception as e:
                logger.warning(f"Could not load cache ({e}), starting fresh.")
                self._data = {}
        else:
            self._data = {}
            logger.info(f"New score cache: {self._cache_path.name}")

    def _key(self, image_hash: str, mr_name: str) -> str:
        return f"{image_hash}|{mr_name}"

    def get(
        self, image_hash: str, mr_name: str
    ) -> Tuple[Optional[float], Optional[float]]:
        """Retrieve cached (u_score, i_score). Returns (None, None) on miss."""
        if not self.enabled:
            return None, None
        entry = self._data.get(self._key(image_hash, mr_name))
        if entry is None:
            return None, None
        return entry[0], entry[1]

    def set(
        self, image_hash: str, mr_name: str, u_score: float, i_score: float
    ) -> None:
        """Store (u_score, i_score) for an image-MR pair."""
        if not self.enabled:
            return
        self._data[self._key(image_hash, mr_name)] = [u_score, i_score]
        self._dirty = True

    def hash_image(self, image) -> str:
        """Public helper to get a stable hash for a PIL image."""
        return _hash_image(image)

    def save(self) -> None:
        """Persist cache to disk (only writes if there are new entries)."""
        if not self.enabled or not self._dirty or self._cache_path is None:
            return
        try:
            with open(self._cache_path, "w") as f:
                json.dump(self._data, f)
            logger.info(
                f"Score cache saved: {len(self._data)} entries → {self._cache_path}"
            )
            self._dirty = False
        except Exception as e:
            logger.warning(f"Could not save cache: {e}")

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        status = "enabled" if self.enabled else "disabled"
        return (
            f"ScoreCache({status}, {len(self._data)} entries, "
            f"model_hash={getattr(self, '_model_hash', 'N/A')})"
        )
