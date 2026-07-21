import torch
import torch.nn.functional as F
import numpy as np

class CUIMTPPrioritizer:
    """Class-Adaptive Uncertainty-Interpretability Metamorphic Test Case Prioritization (Base Paper)."""
    
    def __init__(self, model, cam_extractor, alpha: float = 0.5):
        self.model = model
        self.cam_extractor = cam_extractor
        self.alpha = alpha

    def compute_uncertainty_score(self, probs_orig: torch.Tensor, probs_trans: torch.Tensor) -> float:
        """Computes Shannon entropy change + KL-Divergence divergence."""
        eps = 1e-9
        ent_orig = -torch.sum(probs_orig * torch.log(probs_orig + eps)).item()
        ent_trans = -torch.sum(probs_trans * torch.log(probs_trans + eps)).item()
        kl = F.kl_div(probs_trans.log(), probs_orig, reduction='batchmean').item()
        return abs(ent_trans - ent_orig) + kl

    def compute_interpretability_drift(self, cam_orig: torch.Tensor, cam_trans: torch.Tensor) -> float:
        """Computes Cosine distance between normalized saliency maps."""
        flat_orig = cam_orig.view(-1)
        flat_trans = cam_trans.view(-1)
        cosine_sim = F.cosine_similarity(flat_orig.unsqueeze(0), flat_trans.unsqueeze(0))
        return (1.0 - cosine_sim).item()

    def prioritize_test_suite(self, test_dataset: list, transform_func) -> list:
        """Ranks an unlabelled test suite in descending order of fault likelihood."""
        self.model.eval()
        scored_suite = []

        for idx, img_tensor in enumerate(test_dataset):
            # 1. Base Prediction
            with torch.no_grad():
                logits_orig = self.model(img_tensor)
                probs_orig = torch.softmax(logits_orig, dim=1)[0]
                pred_class = torch.argmax(probs_orig).item()

            # 2. Apply Metamorphic Transformation
            trans_tensor = transform_func(img_tensor)

            # 3. Transformed Prediction
            with torch.no_grad():
                logits_trans = self.model(trans_tensor)
                probs_trans = torch.softmax(logits_trans, dim=1)[0]

            # 4. Metrics
            u_score = self.compute_uncertainty_score(probs_orig, probs_trans)
            cam_orig = self.cam_extractor.get_saliency_map(img_tensor, pred_class)
            cam_trans = self.cam_extractor.get_saliency_map(trans_tensor, pred_class)
            i_score = self.compute_interpretability_drift(cam_orig, cam_trans)

            cui_score = (self.alpha * u_score) + ((1.0 - self.alpha) * i_score)
            scored_suite.append({
                "test_id": idx,
                "predicted_class": pred_class,
                "uncertainty_score": u_score,
                "interpretability_score": i_score,
                "cui_score": cui_score
            })

        # Class-Adaptive Normalization
        class_groups = {}
        for item in scored_suite:
            c = item["predicted_class"]
            class_groups.setdefault(c, []).append(item["cui_score"])

        class_means = {c: np.mean(scores) if scores else 1.0 for c, scores in class_groups.items()}

        for item in scored_suite:
            c = item["predicted_class"]
            item["adaptive_priority_score"] = item["cui_score"] / (class_means[c] + 1e-6)

        # Sort descending — highest priority test cases first
        scored_suite.sort(key=lambda x: x["adaptive_priority_score"], reverse=True)
        return scored_suite