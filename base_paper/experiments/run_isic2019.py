"""
ISIC2019 Experiment Runner for CUI-MTP Base Paper Evaluation.
Loads configs/isic2019.yaml and evaluates ResNet-18, ResNet-50, and ConvNeXt-Base.
"""

import os
import sys
import yaml
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from models.loaders import load_model


def load_config(config_path: str = "configs/isic2019.yaml") -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_experiment():
    config_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../configs/isic2019.yaml")
    )
    config = load_config(config_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loaded Configuration: {config['dataset']['name']}")
    print(f"Running on device: {device}\n" + "=" * 50)

    for arch in config["models"]["architectures"]:
        print(f"\nEvaluating Model Architecture: {arch}")
        model = load_model(
            arch=arch,
            num_classes=config["dataset"]["num_classes"],
            pretrained=True,
            device=device,
        )
        model.eval()
        print(f"Successfully loaded {arch}. Executing test prioritization...")


if __name__ == "__main__":
    run_experiment()
