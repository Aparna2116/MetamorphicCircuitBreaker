"""Random Baseline Prioritizer — serves as the lower bound comparison."""

import random
from typing import List

import numpy as np


class RandomPrioritizer:
    """Random baseline test case prioritization.

    Assigns uniform random scores to all test inputs. Used as the
    lower bound in comparison experiments (all other methods should
    outperform random ordering to be considered useful).

    Args:
        seed: Random seed for reproducibility.
    """

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.rng = random.Random(seed)

    def score_batch(self, images: List, *args, **kwargs) -> np.ndarray:
        """Assign random scores to all images."""
        return np.array([self.rng.random() for _ in images])

    def rank(self, images: List, *args, **kwargs) -> List[int]:
        """Return a randomly shuffled ordering of image indices."""
        indices = list(range(len(images)))
        self.rng.shuffle(indices)
        return indices
