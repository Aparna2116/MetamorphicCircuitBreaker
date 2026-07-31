import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import resnet18
from torch.utils.data import DataLoader

# ==========================================================
# Configuration
# ==========================================================

DATA_ROOT = "./data"

BATCH_SIZE = 128
EPOCHS = 50
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_DIR = "./train_resnet/checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ==========================================================
# Data Transformations
# ==========================================================

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010)
    )
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010)
    )
])

# ==========================================================
# Dataset
# ==========================================================

train_dataset = datasets.CIFAR10(
    root=DATA_ROOT,
    train=True,
    download=False,
    transform=train_transform
)

test_dataset = datasets.CIFAR10(
    root=DATA_ROOT,
    train=False,
    download=False,
    transform=test_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

print("Training Images :", len(train_dataset))
print("Testing Images :", len(test_dataset))
print("Classes :", train_dataset.classes)
print("Device:", DEVICE)

# ==========================================================
# Model
# ==========================================================

model = resnet18(weights=None)

# Modify ResNet for CIFAR-10
model.conv1 = nn.Conv2d(
    3,
    64,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=False
)

model.maxpool = nn.Identity()

model.fc = nn.Linear(model.fc.in_features, 10)

model = model.to(DEVICE)

# ==========================================================
# Loss and Optimizer
# ==========================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = optim.lr_scheduler.StepLR(
    optimizer,
    step_size=20,
    gamma=0.1
)

# ==========================================================
# Training Loop
# ==========================================================

best_accuracy = 0

for epoch in range(EPOCHS):
    print("Epoch {}/{}".format(epoch + 1, EPOCHS))

    model.train()

    running_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = outputs.max(1)

        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    train_accuracy = 100.0 * correct / total

    # ---------------- Evaluation ----------------

    model.eval()

    test_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            test_loss += loss.item()

            _, predicted = outputs.max(1)

            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    test_accuracy = 100.0 * correct / total

    scheduler.step()

    print("=" * 60)
    print(f"Epoch {epoch+1}/{EPOCHS}")
    print(f"Train Loss : {running_loss/len(train_loader):.4f}")
    print(f"Train Accuracy : {train_accuracy:.2f}%")
    print(f"Test Loss : {test_loss/len(test_loader):.4f}")
    print(f"Test Accuracy : {test_accuracy:.2f}%")

    # Save Best Model

    if test_accuracy > best_accuracy:

        best_accuracy = test_accuracy

        torch.save(
            model.state_dict(),
            os.path.join(CHECKPOINT_DIR, "best_resnet18.pth")
        )

        print("Best model saved.")

print("=" * 60)
print(f"Best Test Accuracy : {best_accuracy:.2f}%")
print("Training Complete.")

torch.save(
    model.state_dict(),
    os.path.join(CHECKPOINT_DIR, "final_resnet18.pth")
)

print("Final model saved.")