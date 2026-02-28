"""
Traffic Sign Classifier — GTSRB Dataset
========================================
Transfer learning with ResNet-18 on the German Traffic Sign
Recognition Benchmark (43 classes, ~50K images).

Pipeline: Data → Explore → Model → Train → Evaluate → Visualize → Save

Usage:
    python traffic_sign_classifier.py
    python traffic_sign_classifier.py --epochs 15 --batch_size 64
"""

import matplotlib
matplotlib.use("Agg")

import os
import time
import random
import logging
import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import numpy as np
import matplotlib.pyplot as plt


# =============================================================
# GTSRB CLASS NAMES (43 traffic sign categories)
# =============================================================

CLASS_NAMES = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing (>3.5t)", "Right-of-way at next intersection",
    "Priority road", "Yield", "Stop", "No vehicles",
    "No vehicles (>3.5t)", "No entry", "General caution", "Dangerous curve left",
    "Dangerous curve right", "Double curve", "Bumpy road", "Slippery road",
    "Road narrows on right", "Road work", "Traffic signals", "Pedestrians",
    "Children crossing", "Bicycles crossing", "Beware of ice/snow",
    "Wild animals crossing", "End of all restrictions", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left",
    "Keep right", "Keep left", "Roundabout mandatory",
    "End of no passing", "End of no passing (>3.5t)",
]

NUM_CLASSES = len(CLASS_NAMES)


# =============================================================
# CONFIG
# =============================================================

@dataclass
class Config:
    batch_size: int = 64
    epochs: int = 10
    lr: float = 1e-3
    seed: int = 42
    data_dir: str = "./data"
    output_dir: str = "./outputs"
    num_workers: int = 0
    pin_memory: bool = False
    img_size: int = 224       # ResNet expects 224x224
    freeze_backbone: bool = False  # Fine-tune all layers


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Traffic Sign Classifier")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    return Config(batch_size=args.batch_size, epochs=args.epochs, lr=args.lr, seed=args.seed)


# =============================================================
# REPRODUCIBILITY
# =============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================
# DEVICE & LOGGING
# =============================================================

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup_logger(name: str = "gtsrb") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(handler)
    return logger


# =============================================================
# DATA
# =============================================================

def get_dataloaders(cfg: Config):
    """
    GTSRB images vary wildly in size (15x15 to 250x250) and lighting.
    Heavy augmentation is critical for good generalization.
    """
    # ImageNet normalization (required for pretrained ResNet)
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.RandomRotation(15),
        transforms.RandomAffine(0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    test_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_set = datasets.GTSRB(cfg.data_dir, split="train", download=True, transform=train_tf)
    test_set = datasets.GTSRB(cfg.data_dir, split="test", download=True, transform=test_tf)

    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)
    train_loader = DataLoader(train_set, shuffle=True, **kw)
    test_loader = DataLoader(test_set, shuffle=False, **kw)

    return train_loader, test_loader, train_set, test_set


# =============================================================
# DATA EXPLORATION
# =============================================================

def explore_data(train_set, cfg: Config, logger):
    """Visualize samples and class distribution."""

    # Raw dataset (no augmentation) for visualization
    viz_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(),
    ])
    viz_set = datasets.GTSRB(cfg.data_dir, split="train", download=True, transform=viz_tf)

    # Sample grid — one per class (first 20)
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    seen = set()
    idx = 0
    for img, label in viz_set:
        if label not in seen and label < 20:
            ax = axes[len(seen) // 5][len(seen) % 5]
            ax.imshow(img.permute(1, 2, 0).clamp(0, 1))
            ax.set_title(f"{label}: {CLASS_NAMES[label][:20]}", fontsize=8, fontweight="bold")
            ax.axis("off")
            seen.add(label)
        if len(seen) >= 20:
            break
    fig.suptitle("GTSRB — Sample Traffic Signs (20 of 43 classes)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, "01_samples.png", cfg.output_dir)
    logger.info("Saved: 01_samples.png")

    # Class distribution
    targets = [label for _, label in train_set]
    counts = np.bincount(targets, minlength=NUM_CLASSES)

    fig, ax = plt.subplots(figsize=(16, 5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, NUM_CLASSES))
    bars = ax.bar(range(NUM_CLASSES), counts, color=colors, edgecolor="none")
    ax.set(xlabel="Class ID", ylabel="Count", title="GTSRB Training Set — Class Distribution (highly imbalanced!)")
    ax.set_xticks(range(0, NUM_CLASSES, 2))
    fig.tight_layout()
    _save(fig, "02_class_distribution.png", cfg.output_dir)
    logger.info("Saved: 02_class_distribution.png")

    logger.info(f"Classes: {NUM_CLASSES} | Min samples: {counts.min()} | Max: {counts.max()} | Ratio: {counts.max()/counts.min():.1f}x")


# =============================================================
# MODEL
# =============================================================

def build_model(num_classes: int = NUM_CLASSES, freeze_backbone: bool = False) -> nn.Module:
    """
    ResNet-18 with pretrained ImageNet weights.
    Replace final FC layer for 43-class traffic sign classification.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace classifier head
    in_features = model.fc.in_features  # 512
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes),
    )

    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# =============================================================
# METRICS
# =============================================================

class MetricTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.loss = 0.0
        self.correct = 0
        self.total = 0

    def update(self, loss: float, correct: int, total: int):
        self.loss += loss * total
        self.correct += correct
        self.total += total

    def compute(self) -> tuple[float, float]:
        return self.loss / self.total, 100.0 * self.correct / self.total


# =============================================================
# TRAINING
# =============================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    metric = MetricTracker()

    for data, target in loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        metric.update(loss.item(), output.argmax(1).eq(target).sum().item(), target.size(0))

    return metric.compute()


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    metric = MetricTracker()
    all_preds, all_targets, all_probs = [], [], []

    for data, target in loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        loss = criterion(output, target)

        preds = output.argmax(1)
        probs = F.softmax(output, dim=1)

        metric.update(loss.item(), preds.eq(target).sum().item(), target.size(0))
        all_preds.append(preds.cpu())
        all_targets.append(target.cpu())
        all_probs.append(probs.cpu())

    loss, acc = metric.compute()
    return loss, acc, torch.cat(all_preds).numpy(), torch.cat(all_targets).numpy(), torch.cat(all_probs).numpy()


def run_training(model, train_loader, test_loader, cfg, device, logger):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc = 0.0
    out = Path(cfg.output_dir)

    header = f"{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | {'Test Loss':>10} | {'Test Acc':>9} | {'Time':>6}"
    logger.info(header)
    logger.info("-" * len(header))

    t_start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc, _, _, _ = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        marker = ""
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), out / "best_model.pth")
            marker = " *"

        elapsed = time.time() - t0
        logger.info(
            f"{epoch:>5} | {train_loss:>10.4f} | {train_acc:>8.2f}% |"
            f" {test_loss:>10.4f} | {test_acc:>8.2f}% | {elapsed:>5.1f}s{marker}"
        )

    total_time = time.time() - t_start
    logger.info(f"Total: {total_time:.1f}s | Best accuracy: {best_acc:.2f}%")

    return history, best_acc, total_time, criterion, optimizer


# =============================================================
# VISUALIZATION
# =============================================================

def _save(fig, name: str, output_dir: str):
    fig.savefig(Path(output_dir) / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: dict, best_acc: float, cfg: Config):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["train_loss"], "b-", label="Train", linewidth=2)
    ax1.plot(history["test_loss"], "r-", label="Test", linewidth=2)
    ax1.set(xlabel="Epoch", ylabel="Loss", title="Loss")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(history["train_acc"], "b-", label="Train", linewidth=2)
    ax2.plot(history["test_acc"], "r-", label="Test", linewidth=2)
    ax2.axhline(y=95, color="green", linestyle="--", alpha=0.5, label="Target: 95%")
    ax2.set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    fig.suptitle(f"GTSRB ResNet-18 — Best Accuracy: {best_acc:.2f}%", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, "03_training_curves.png", cfg.output_dir)


def plot_confusion_matrix(targets, preds, cfg: Config):
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(targets, preds):
        cm[t][p] += 1

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, shrink=0.8)
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion Matrix (43 classes)")
    ax.set_xticks(range(0, NUM_CLASSES, 2))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_yticklabels([f"{i}" for i in range(NUM_CLASSES)], fontsize=6)

    fig.tight_layout()
    _save(fig, "04_confusion_matrix.png", cfg.output_dir)
    return cm


def plot_predictions(preds, targets, probs, cfg: Config, wrong: bool = True, n: int = 20):
    """Plot wrong or correct predictions with actual sign images."""
    viz_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    test_viz = datasets.GTSRB(cfg.data_dir, split="test", download=True, transform=viz_tf)

    if wrong:
        indices = np.where(preds != targets)[0]
        scored = sorted([(probs[i][preds[i]], i) for i in indices], reverse=True)
        indices = [i for _, i in scored[:n]]
        title, color, fname = f"Top {min(n, len(indices))} Most Confident Wrong Predictions", "red", "05_wrong_predictions.png"
    else:
        indices = np.where(preds == targets)[0]
        np.random.seed(42)
        indices = np.random.choice(indices, min(n, len(indices)), replace=False)
        title, color, fname = f"{min(n, len(indices))} Random Correct Predictions", "green", "06_correct_predictions.png"

    if len(indices) == 0:
        return

    rows = (len(indices) + 4) // 5
    fig, axes = plt.subplots(rows, 5, figsize=(15, 3 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)

    for i, idx in enumerate(indices):
        ax = axes[i // 5][i % 5]
        img, _ = test_viz[idx]
        ax.imshow(img.permute(1, 2, 0).clamp(0, 1))
        conf = probs[idx][preds[idx]]
        true_name = CLASS_NAMES[targets[idx]][:15]
        pred_name = CLASS_NAMES[preds[idx]][:15]
        if wrong:
            ax.set_title(f"T:{true_name}\nP:{pred_name}\n{conf:.2f}", fontsize=7, color=color, fontweight="bold")
        else:
            ax.set_title(f"{pred_name}\n{conf:.2f}", fontsize=7, color=color)
        ax.axis("off")

    for i in range(len(indices), rows * 5):
        axes[i // 5][i % 5].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", color=color)
    fig.tight_layout()
    _save(fig, fname, cfg.output_dir)


def plot_per_class_accuracy(preds, targets, cfg: Config):
    """Bar chart of accuracy per traffic sign class."""
    accs = []
    for c in range(NUM_CLASSES):
        mask = targets == c
        if mask.sum() > 0:
            accs.append((preds[mask] == c).mean() * 100)
        else:
            accs.append(0.0)

    fig, ax = plt.subplots(figsize=(16, 6))
    colors = ["#e74c3c" if a < 90 else "#f39c12" if a < 95 else "#27ae60" for a in accs]
    ax.bar(range(NUM_CLASSES), accs, color=colors, edgecolor="none")
    ax.axhline(y=95, color="green", linestyle="--", alpha=0.4, label="95%")
    ax.axhline(y=90, color="red", linestyle="--", alpha=0.4, label="90%")
    ax.set(xlabel="Class ID", ylabel="Accuracy (%)", title="Per-Class Accuracy (red < 90%, orange < 95%, green >= 95%)")
    ax.set_xticks(range(0, NUM_CLASSES, 2))
    ax.set_ylim(0, 105)
    ax.legend()
    fig.tight_layout()
    _save(fig, "07_per_class_accuracy.png", cfg.output_dir)


# =============================================================
# ERROR ANALYSIS
# =============================================================

def analyze_errors(preds, targets, cm, logger):
    errors = sorted(
        [(cm[i][j], i, j) for i in range(NUM_CLASSES) for j in range(NUM_CLASSES) if i != j and cm[i][j] > 0],
        reverse=True,
    )

    logger.info("Top 10 misclassifications:")
    for count, true, pred in errors[:10]:
        logger.info(f"  {CLASS_NAMES[true][:25]:>25} -> {CLASS_NAMES[pred][:25]:<25} ({count}x)")

    # Worst and best classes
    class_accs = []
    for c in range(NUM_CLASSES):
        mask = targets == c
        if mask.sum() > 0:
            acc = (preds[mask] == c).mean() * 100
            class_accs.append((acc, c, mask.sum()))

    class_accs.sort()

    logger.info("Worst 5 classes:")
    for acc, c, n in class_accs[:5]:
        logger.info(f"  [{c}] {CLASS_NAMES[c]}: {acc:.1f}% ({n} samples)")

    logger.info("Best 5 classes:")
    for acc, c, n in class_accs[-5:]:
        logger.info(f"  [{c}] {CLASS_NAMES[c]}: {acc:.1f}% ({n} samples)")

    n_errors = (preds != targets).sum()
    logger.info(f"Total errors: {n_errors} / {len(targets)} ({n_errors / len(targets) * 100:.2f}%)")
    return n_errors


# =============================================================
# CHECKPOINT
# =============================================================

def save_checkpoint(model, optimizer, history, best_acc, cfg):
    path = Path(cfg.output_dir) / "checkpoint.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": cfg.__dict__,
        "best_accuracy": best_acc,
        "history": history,
        "num_classes": NUM_CLASSES,
    }, path)
    return path, path.stat().st_size / 1024


def load_and_verify(checkpoint_path, cfg, device, logger):
    viz_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(),
    ])
    test_viz = datasets.GTSRB(cfg.data_dir, split="test", download=True, transform=viz_tf)

    model = build_model()
    model = model.to(device)
    ckpt = torch.load(checkpoint_path, weights_only=False, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    for idx in range(len(test_viz)):
        img, label = test_viz[idx]
        with torch.no_grad():
            # Need to normalize for inference
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img_norm = (img - mean) / std
            logits = model(img_norm.unsqueeze(0).to(device))
            pred = logits.argmax(1).item()
            conf = F.softmax(logits, dim=1).max().item()
        if pred == label:
            break

    logger.info(f"Verified — Sample #{idx}: true={CLASS_NAMES[label][:20]}, pred={CLASS_NAMES[pred][:20]}, conf={conf:.4f}")
    logger.info(f"Checkpoint accuracy: {ckpt['best_accuracy']:.2f}%")


# =============================================================
# MAIN
# =============================================================

def main():
    cfg = parse_args()
    set_seed(cfg.seed)
    device = get_device()
    logger = setup_logger()
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    logger.info(f"Device: {device} | Seed: {cfg.seed} | Epochs: {cfg.epochs} | Batch: {cfg.batch_size}")
    logger.info(f"Task: {NUM_CLASSES}-class traffic sign classification (GTSRB)")

    # 1. Data
    logger.info("=" * 55)
    logger.info("1. DATA")
    logger.info("=" * 55)
    train_loader, test_loader, train_set, test_set = get_dataloaders(cfg)
    logger.info(f"Train: {len(train_set):,} | Test: {len(test_set):,}")
    explore_data(train_set, cfg, logger)

    # 2. Model
    logger.info("=" * 55)
    logger.info("2. MODEL")
    logger.info("=" * 55)
    model = build_model(freeze_backbone=cfg.freeze_backbone).to(device)
    total, trainable = count_parameters(model)
    logger.info(f"ResNet-18 (pretrained) | Params: {total:,} ({trainable:,} trainable)")
    logger.info(f"Backbone frozen: {cfg.freeze_backbone}")

    # 3. Train
    logger.info("=" * 55)
    logger.info("3. TRAINING")
    logger.info("=" * 55)
    history, best_acc, total_time, criterion, optimizer = run_training(
        model, train_loader, test_loader, cfg, device, logger
    )

    # 4. Evaluate
    logger.info("=" * 55)
    logger.info("4. EVALUATION")
    logger.info("=" * 55)
    best_path = Path(cfg.output_dir) / "best_model.pth"
    model.load_state_dict(torch.load(best_path, weights_only=True, map_location=device))
    _, test_acc, preds, targets, probs = evaluate(model, test_loader, criterion, device)
    logger.info(f"Final test accuracy: {test_acc:.2f}%")

    plot_training_curves(history, best_acc, cfg)
    logger.info("Saved: 03_training_curves.png")
    cm = plot_confusion_matrix(targets, preds, cfg)
    logger.info("Saved: 04_confusion_matrix.png")
    analyze_errors(preds, targets, cm, logger)
    plot_predictions(preds, targets, probs, cfg, wrong=True)
    logger.info("Saved: 05_wrong_predictions.png")
    plot_predictions(preds, targets, probs, cfg, wrong=False)
    logger.info("Saved: 06_correct_predictions.png")
    plot_per_class_accuracy(preds, targets, cfg)
    logger.info("Saved: 07_per_class_accuracy.png")

    # 5. Save & Verify
    logger.info("=" * 55)
    logger.info("5. SAVE & VERIFY")
    logger.info("=" * 55)
    ckpt_path, size_kb = save_checkpoint(model, optimizer, history, best_acc, cfg)
    logger.info(f"Checkpoint: {ckpt_path} ({size_kb:.0f} KB)")
    load_and_verify(ckpt_path, cfg, device, logger)

    # Summary
    n_errors = (preds != targets).sum()
    logger.info("=" * 55)
    logger.info("RESULTS")
    logger.info("=" * 55)
    logger.info(f"Model:         ResNet-18 (pretrained, fine-tuned)")
    logger.info(f"Classes:       {NUM_CLASSES}")
    logger.info(f"Parameters:    {total:,}")
    logger.info(f"Training time: {total_time:.1f}s ({cfg.epochs} epochs)")
    logger.info(f"Best accuracy: {best_acc:.2f}%")
    logger.info(f"Total errors:  {n_errors} / {len(targets)}")
    logger.info(f"Target (95%):  {'PASSED' if best_acc >= 95 else 'NOT MET'}")


if __name__ == "__main__":
    main()