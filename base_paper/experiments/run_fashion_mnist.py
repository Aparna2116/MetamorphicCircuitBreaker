"""
Fashion-MNIST Experiment Runner for CUI-MTP Base Paper Evaluation.
Evaluates ResNet-18, ResNet-50, and ConvNeXt-Base.
"""

import os
import sys
import yaml
import torch
import torchvision
import torchvision.transforms as transforms

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from models.loaders import load_model
from base_paper.prioritization.ui_sumrank_prioritizer import UISumRankPrioritizer
from base_paper.evaluation.metrics import evaluate_method


def get_target_layer(model: torch.nn.Module, arch: str):
    if "resnet" in arch:
        return model.layer4[-1]
    elif "convnext" in arch:
        return model.features[-1]
    raise ValueError(f"Unsupported architecture: {arch}")


def run_experiment():
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../configs/fashion_mnist.yaml"))
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loaded Configuration: {config['dataset']['name']}")
    print(f"Running on device: {device}\n" + "=" * 50)

    # 1. Dataset Preprocessing (Convert Grayscale 1x28x28 -> 3x224x224 for PyTorch models)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    dataset = torchvision.datasets.FashionMNIST(
        root=config["dataset"]["data_dir"], train=False, download=True
    )
    images = [img for img, _ in dataset]
    labels = [label for _, label in dataset]

    # 2. Iterate over all 3 models from the paper
    for arch in config["models"]["architectures"]:
        print(f"\n--- Evaluating Model Architecture: {arch} ---")
        model = load_model(arch=arch, num_classes=10, pretrained=True, device=device)
        model.eval()

        # Compute predictions to label misclassifications (faults)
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

        # 4. Compute Metrics
        metrics = evaluate_method("UI-SumRank", order, fault_labels)
        print(f"[{arch}] Prioritization Completed -> APFD: {metrics.apfd:.4f}")


if __name__ == "__main__":
    run_experiment()
