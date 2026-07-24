"""
Grad-CAM Qualitative Case Study Visualizer
============================================
Generates the side-by-side Grad-CAM overlay visualizations from the paper's
qualitative analysis section (Fig. 4–6 style).

Shows: original image, transformed image, Grad-CAM heatmap (original),
       Grad-CAM heatmap (transformed), and the drift score.

Usage:
    from scripts.gradcam_visualizer import GradCAMVisualizer
    viz = GradCAMVisualizer(model, target_layer)
    viz.visualize_top_cases(ranked_suite, test_images, preprocess, n=5,
                            save_dir="results/gradcam_cases/")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

try:
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    _HAS_MATPLOTLIB = True
except ImportError:
    _HAS_MATPLOTLIB = False
    logger.warning("matplotlib not found. GradCAMVisualizer requires matplotlib.")

try:
    from PIL import Image
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


class GradCAMExtractorSimple:
    """Lightweight Grad-CAM extractor using PyTorch hooks.

    Used when pytorch-grad-cam is not installed.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(module, input, output):
            self._activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self._hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Generate a Grad-CAM heatmap.

        Args:
            input_tensor: Input tensor of shape (1, C, H, W).
            class_idx: Target class index.

        Returns:
            Normalized heatmap of shape (H, W), values in [0, 1].
        """
        self.model.eval()
        self.model.zero_grad()
        output = self.model(input_tensor)
        score = output[0, class_idx]
        score.backward()

        if self._gradients is None or self._activations is None:
            return np.zeros((input_tensor.shape[-2], input_tensor.shape[-1]))

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam).squeeze().cpu().numpy()

        # Resize to input spatial dims
        h, w = input_tensor.shape[-2], input_tensor.shape[-1]
        try:
            import torch.nn.functional as F
            cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float()
            cam_resized = F.interpolate(cam_t, size=(h, w), mode="bilinear",
                                        align_corners=False).squeeze().numpy()
        except Exception:
            cam_resized = cam

        # Normalize to [0, 1]
        cam_min, cam_max = cam_resized.min(), cam_resized.max()
        if cam_max - cam_min > 1e-8:
            cam_resized = (cam_resized - cam_min) / (cam_max - cam_min)
        return cam_resized

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


class GradCAMVisualizer:
    """Grad-CAM qualitative case study generator.

    Produces side-by-side visualizations of:
      - Original image with Grad-CAM overlay
      - Transformed image with Grad-CAM overlay
      - Drift annotation

    Args:
        model: PyTorch model in eval mode.
        target_layer: Convolutional layer to extract Grad-CAM from.
        device: Torch device.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.model.eval()
        self.device = torch.device(device)
        self._extractor = GradCAMExtractorSimple(model, target_layer)

    def visualize_top_cases(
        self,
        ranked_suite: List[Dict[str, Any]],
        test_images: List,
        preprocess_transform,
        n: int = 5,
        mr_transform=None,
        save_dir: Optional[str] = None,
        title_prefix: str = "High-Risk",
    ) -> None:
        """Visualize the top-N highest-priority test cases.

        Args:
            ranked_suite: Sorted output from CUIMTPPrioritizer.prioritize().
            test_images: Original PIL images.
            preprocess_transform: Torchvision preprocessing.
            n: Number of cases to visualize.
            mr_transform: Optional MR transform to apply to images.
                          If None, uses a simple horizontal flip.
            save_dir: Directory to save figures. If None, shows interactively.
            title_prefix: Prefix for figure titles.
        """
        if not _HAS_MATPLOTLIB:
            logger.error("matplotlib required for visualization.")
            return

        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)

        # Default transform: horizontal flip
        if mr_transform is None:
            import torchvision.transforms.functional as TF
            mr_transform = lambda t: TF.hflip(t)

        top_n = ranked_suite[:n]

        for rank, item in enumerate(top_n):
            test_id = item["test_id"]
            pred_class = item["predicted_class"]
            score = item.get("adaptive_priority_score", item.get("cui_score", 0.0))
            is_fault = item.get("is_fault")
            fault_str = "FAULT" if is_fault else ("OK" if is_fault is False else "?")

            img = test_images[test_id]
            t_orig = preprocess_transform(img).unsqueeze(0).to(self.device)
            t_trans = mr_transform(t_orig)

            # Grad-CAM
            cam_orig = self._extractor.generate(t_orig, pred_class)
            cam_trans = self._extractor.generate(t_trans, pred_class)

            # Drift = 1 - cosine similarity
            flat_o = cam_orig.flatten()
            flat_t = cam_trans.flatten()
            norm_o = np.linalg.norm(flat_o) + 1e-9
            norm_t = np.linalg.norm(flat_t) + 1e-9
            drift = float(1.0 - np.dot(flat_o / norm_o, flat_t / norm_t))

            # Plot
            fig, axes = plt.subplots(2, 2, figsize=(10, 8))
            fig.suptitle(
                f"Rank {rank+1} | Test #{test_id} | Class {pred_class} "
                f"| Score={score:.3f} | {fault_str}",
                fontsize=13, fontweight="bold",
            )

            # Row 0: images
            axes[0, 0].imshow(self._to_displayable(t_orig))
            axes[0, 0].set_title("Original Image")
            axes[0, 0].axis("off")

            axes[0, 1].imshow(self._to_displayable(t_trans))
            axes[0, 1].set_title("Transformed Image")
            axes[0, 1].axis("off")

            # Row 1: Grad-CAM overlays
            axes[1, 0].imshow(self._to_displayable(t_orig))
            axes[1, 0].imshow(cam_orig, cmap="jet", alpha=0.5)
            axes[1, 0].set_title("Grad-CAM (Original)")
            axes[1, 0].axis("off")

            axes[1, 1].imshow(self._to_displayable(t_trans))
            axes[1, 1].imshow(cam_trans, cmap="jet", alpha=0.5)
            axes[1, 1].set_title(f"Grad-CAM (Transformed)\nDrift = {drift:.4f}")
            axes[1, 1].axis("off")

            plt.tight_layout()

            if save_dir:
                path = Path(save_dir) / f"{title_prefix}_rank{rank+1:02d}_id{test_id}.png"
                fig.savefig(path, bbox_inches="tight", dpi=120)
                logger.info(f"Saved: {path}")
                plt.close(fig)
            else:
                plt.show()

    def visualize_comparison(
        self,
        high_risk: List[Dict[str, Any]],
        low_risk: List[Dict[str, Any]],
        test_images: List,
        preprocess_transform,
        n: int = 3,
        save_path: Optional[str] = None,
    ) -> None:
        """High-risk vs low-risk comparison visualization.

        Mirrors the qualitative comparison in the paper (Fig. 5–6 style).

        Args:
            high_risk: Top-N ranked items (highest priority).
            low_risk: Bottom-N ranked items (lowest priority).
            test_images: PIL image list.
            preprocess_transform: Preprocessing pipeline.
            n: Number of pairs to show.
            save_path: If set, saves to this path.
        """
        if not _HAS_MATPLOTLIB:
            return

        n = min(n, len(high_risk), len(low_risk))
        fig, axes = plt.subplots(n, 4, figsize=(16, n * 4))
        if n == 1:
            axes = axes[np.newaxis, :]

        fig.suptitle("High-Risk vs Low-Risk Grad-CAM Comparison", fontsize=15, fontweight="bold")

        col_titles = ["High-Risk Original", "High-Risk Grad-CAM",
                      "Low-Risk Original", "Low-Risk Grad-CAM"]
        for col, title in enumerate(col_titles):
            axes[0, col].set_title(title, fontsize=11, fontweight="bold")

        for row in range(n):
            for col_offset, items in enumerate([(high_risk, 0), (low_risk, 2)]):
                ranked_list, col = items
                item = ranked_list[row]
                test_id = item["test_id"]
                pred_class = item["predicted_class"]
                score = item.get("adaptive_priority_score", 0)

                img = test_images[test_id]
                t = preprocess_transform(img).unsqueeze(0).to(self.device)
                cam = self._extractor.generate(t, pred_class)

                axes[row, col].imshow(self._to_displayable(t))
                axes[row, col].set_ylabel(f"Score={score:.3f}", fontsize=9)
                axes[row, col].axis("off")

                axes[row, col + 1].imshow(self._to_displayable(t))
                axes[row, col + 1].imshow(cam, cmap="jet", alpha=0.45)
                axes[row, col + 1].axis("off")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=120)
            logger.info(f"Comparison saved to {save_path}")
            plt.close()
        else:
            plt.show()

    def cleanup(self) -> None:
        """Remove all registered hooks."""
        self._extractor.remove_hooks()

    @staticmethod
    def _to_displayable(tensor: torch.Tensor) -> np.ndarray:
        """Convert preprocessed tensor to displayable numpy array."""
        img = tensor.squeeze().cpu().numpy()
        if img.ndim == 3:
            img = img.transpose(1, 2, 0)
        # Undo rough normalization (clamp to [0,1])
        img = (img - img.min()) / (img.max() - img.min() + 1e-9)
        return np.clip(img, 0, 1)
