"""
UI-SumRank Prioritizer — High-Level Interface
==============================================
End-to-end wrapper that combines UISumRankScorer with convenient
ranking output compatible with the evaluation pipeline.
"""

from typing import List, Optional, Tuple, Union

import numpy as np
import torch.nn as nn
from PIL import Image

from base_paper.metamorphic_relations.base_mr import MetamorphicRelation
from base_paper.metamorphic_relations.registry import MRRegistry
from base_paper.scoring.interpretability import InterpretabilityScorer
from base_paper.scoring.ui_sumrank import ScoredTestCase, UISumRankScorer
from base_paper.scoring.uncertainty import UncertaintyScorer


class UISumRankPrioritizer:
    """High-level UI-SumRank prioritizer for end-to-end test case ranking.

    This class bundles uncertainty and interpretability scorers together
    and provides a simple interface for ranking test cases.

    Args:
        model: PyTorch model for inference.
        target_layer: Convolutional layer for Grad-CAM extraction.
        device: Torch device ('cpu' or 'cuda').
        class_adaptive: Enable class-adaptive normalization (default: True).
        mr_registry: MR registry to use. Defaults to all 8 paper MRs.

    Example:
        >>> prioritizer = UISumRankPrioritizer(
        ...     model=resnet18,
        ...     target_layer=resnet18.layer4[-1],
        ...     device='cuda',
        ...     class_adaptive=True
        ... )
        >>> ranked = prioritizer.rank(
        ...     images=test_images,
        ...     ground_truth_labels=test_labels  # optional
        ... )
        >>> for tc in ranked[:10]:  # top-10 highest priority
        ...     print(f"idx={tc.index}, UI={tc.ui_score:.4f}, fault={tc.is_fault}")
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
        device: Union[str, "torch.device"] = "cpu",
        class_adaptive: bool = True,
        mr_registry: Optional[MRRegistry] = None,
    ) -> None:
        self.model = model
        self.device = device
        self.class_adaptive = class_adaptive
        self.mr_registry = mr_registry or MRRegistry(use_defaults=True)

        # Build component scorers
        self.u_scorer = UncertaintyScorer(model, device)
        self.i_scorer = InterpretabilityScorer(model, target_layer, device)
        self.ui_scorer = UISumRankScorer(
            self.u_scorer, self.i_scorer, class_adaptive=class_adaptive
        )

    def rank(
        self,
        images: List[Image.Image],
        preprocess_transform: callable = None,
        ground_truth_labels: Optional[List[int]] = None,
        mrs: Optional[List[MetamorphicRelation]] = None,
        verbose: bool = True,
    ) -> List[ScoredTestCase]:
        """Rank test cases using UI-SumRank prioritization.

        Args:
            images: List of PIL test images.
            preprocess_transform: Preprocessing pipeline for the model.
            ground_truth_labels: True class labels (optional, used only for
                fault labeling in evaluation — not used for scoring).
            mrs: List of MRs to apply. Defaults to all registered MRs.
            verbose: Show progress bars.

        Returns:
            List of ScoredTestCase objects sorted by priority (highest first).
        """
        if mrs is None:
            mrs = self.mr_registry.get_all()

        return self.ui_scorer.score_and_rank(
            images=images,
            mrs=mrs,
            preprocess_transform=preprocess_transform,
            ground_truth_labels=ground_truth_labels,
            verbose=verbose,
        )

    def get_priority_order(
        self,
        images: List[Image.Image],
        preprocess_transform: callable = None,
        ground_truth_labels: Optional[List[int]] = None,
    ) -> List[int]:
        """Get just the priority ordering as a list of original indices.

        Args:
            images: List of PIL images.
            preprocess_transform: Preprocessing pipeline.
            ground_truth_labels: Optional true labels.

        Returns:
            List of original dataset indices sorted by priority (highest first).
        """
        ranked = self.rank(images, preprocess_transform, ground_truth_labels)
        return [tc.index for tc in ranked]
