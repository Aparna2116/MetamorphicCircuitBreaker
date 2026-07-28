"""
ISIC2019 Experiment Runner for CUI-MTP Base Paper Evaluation.
Loads configs/isic2019.yaml and evaluates ResNet-18, ResNet-50, and ConvNeXt-Base.
"""

import os
import sys
import yaml
import torch
import torchvision.transforms as transforms
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from models.loaders import load_model
from base_paper.prioritization.ui_sumrank_prioritizer import UISumRankPrioritizer
from base_paper.evaluation.metrics import evaluate_method


def load_config(config_path: str = "configs/isic2019.yaml") -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_target_layer(model: torch.nn.Module, arch: str):
    """Returns the target layer for Grad-CAM based on architecture."""
    if "resnet" in arch:
        return model.layer4[-1]
    elif "convnext" in arch:
        return model.features[-1]
    raise ValueError(f"Unsupported architecture for Grad-CAM: {arch}")


def load_isic2019_dataset(data_dir: str, image_size=(224, 224)):
    """
    Helper to load ISIC2019 dataset samples.
    Expects standard image folder structure or returns loaded PIL images and ground truth labels.
    """
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    
    # Standard PyTorch ImageFolder assuming dataset directory structure
    if os.path.exists(data_dir):
        import torchvision.datasets as datasets
        dataset = datasets.ImageFolder(root=data_dir)
        images = [img for img, _ in dataset]
        labels = [label for _, label in dataset]
    else:
        print(f"Warning: Dataset path '{data_dir}' not found. Returning empty list.")
        images, labels = [], []

    return images, labels, transform


def run_experiment():
    config_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../configs/isic2019.yaml")
    )
    config = load_config(config_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loaded Configuration: {config['dataset']['name']}")
    print(f"Running on device: {device}\n" + "=" * 50)

    # 1. Load Dataset
    data_dir = config["dataset"].get("data_dir", "./data/ISIC2019")
    images, labels, transform = load_isic2019_dataset(data_dir)

    if len(images) == 0:
        print("No ISIC2019 images found. Please verify dataset location in configs/isic2019.yaml.")
        return

    # 2. Iterate over all 3 models specified in the base paper
    for arch in config["models"]["architectures"]:
        print(f"\n--- Evaluating Model Architecture: {arch} ---")
        model = load_model(
            arch=arch,
            num_classes=config["dataset"]["num_classes"],
            pretrained=True,
            device=device,
        )
        model.eval()

        # Compute predictions to label faults (misclassifications)
        predicted_classes = []
        with torch.no_grad():
            for img in images:
                tensor = transform(img).unsqueeze(0).to(device)
                out = model(tensor)
                predicted_classes.append(int(out.argmax(dim=1).item()))

        fault_labels = [labels[i] != predicted_classes[i] for i in range(len(labels))]
        print(f"Detected Faults for {arch}: {sum(fault_labels)}/{len(labels)}")

        # 3. Instantiate Prioritizer & Execute Ranking
        target_layer = get_target_layer(model, arch)
        prioritizer = UISumRankPrioritizer(
            model=model,
            target_layer=target_layer,
            device=device,
            class_adaptive=True
        )

        ranked = prioritizer.rank(images, transform, labels)
        order = [tc.index for tc in ranked]

        # 4. Compute Evaluation Metrics (APFD)
        metrics = evaluate_method("UI-SumRank", order, fault_labels)
        print(f"[{arch}] ISIC2019 Prioritization Completed -> APFD: {metrics.apfd:.4f}")


if __name__ == "__main__":
    run_experiment()
