"""
Fashion-MNIST Experiment Runner for CUI-MTP Base Paper Evaluation.
Loads configs/fashion_mnist.yaml and evaluates ResNet-18, ResNet-50, and ConvNeXt-Base.
"""

import os
import sys
import yaml
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# Add root directory to python path for internal imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from models.loaders import load_model
from base_paper.prioritization.ui_sumrank import UISumRankPrioritizer  # Or CUI-MTP prioritizer
from base_paper.evaluation.metrics import compute_apfd


def load_config(config_path: str = "configs/fashion_mnist.yaml") -> dict:
    """Load configuration parameters from YAML file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_fashion_mnist_dataloader(config: dict):
    """
    Prepare Fashion-MNIST dataset.
    Converts 1-channel grayscale images to 3-channels to match PyTorch model expectations.
    """
    data_cfg = config["dataset"]
    
    transform = transforms.Compose([
        transforms.Resize(data_cfg["image_size"]),
        transforms.Grayscale(num_output_channels=3),  # Convert 1x28x28 -> 3x28x28 for vision models
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    dataset = torchvision.datasets.FashionMNIST(
        root=data_cfg["data_dir"],
        train=False,
        download=True,
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config["evaluation"]["batch_size"],
        shuffle=False
    )
    return dataloader


def run_experiment():
    # 1. Load the exact fashion_mnist.yaml configuration
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../configs/fashion_mnist.yaml"))
    config = load_config(config_path)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loaded Configuration: {config['dataset']['name']}")
    print(f"Running on device: {device}\n" + "="*50)

    # 2. Get Data
    dataloader = get_fashion_mnist_dataloader(config)

    # 3. Iterate over the 3 paper model architectures
    for arch in config["models"]["architectures"]:
        print(f"\nEvaluating Model Architecture: {arch}")
        
        # Load model via updated loaders
        model = load_model(
            arch=arch,
            num_classes=config["dataset"]["num_classes"],
            pretrained=True,
            device=device
        )
        model.eval()

        # Run test case prioritization pipeline
        print(f"Successfully loaded {arch}. Executing test prioritization...")
        
        # [Placeholder for running Metamorphic Transformations, Scoring, and Prioritization]
        # apfd_score = run_prioritization_pipeline(model, dataloader, config)
        
        print(f"Finished evaluation for {arch}.")

if __name__ == "__main__":
    run_experiment()
