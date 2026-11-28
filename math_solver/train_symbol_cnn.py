"""
Train the handwritten math-symbol CNN: MNIST (digits) + HASYv2 (operators).
See math_solver/labels.py for why. Run: python -m math_solver.train_symbol_cnn
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
)
from torch.utils.data import DataLoader, random_split

from math_solver.dataset import MathV1Dataset
from math_solver.labels import NUM_CLASSES, CLASS_INDEX_TO_TOKEN
from math_solver.symbol_classifier import SymbolCNN, MODEL_PATH

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)
MODEL_PATH.parent.mkdir(exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

DEVICE = "cpu"
EPOCHS = 15
BATCH_SIZE = 128
LR = 1e-3
PATIENCE = 3


def main():
    print("Loading MNIST (digits) + HASYv2 (operators)...")
    full_train = MathV1Dataset("train")
    test_ds = MathV1Dataset("test")

    val_size = int(0.1 * len(full_train))
    train_size = len(full_train) - val_size
    train_ds, val_ds = random_split(
        full_train, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} classes={NUM_CLASSES}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256)
    test_loader = DataLoader(test_ds, batch_size=256)

    model = SymbolCNN(NUM_CLASSES).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    best_state = None
    patience_left = PATIENCE

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
        train_loss = running_loss / total
        train_acc = correct / total

        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                logits = model(x)
                loss = criterion(logits, y)
                v_loss += loss.item() * x.size(0)
                v_correct += (logits.argmax(1) == y).sum().item()
                v_total += x.size(0)
        val_loss = v_loss / v_total
        val_acc = v_correct / v_total

        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)
        print(f"Epoch {epoch}/{EPOCHS} - loss: {train_loss:.4f} acc: {train_acc:.4f} "
              f"- val_loss: {val_loss:.4f} val_acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_left = PATIENCE
        else:
            patience_left -= 1
            if patience_left == 0:
                print("Early stopping (val_loss stopped improving).")
                break

    model.load_state_dict(best_state)

    # Evaluate on held-out test set
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            logits = model(x)
            preds = logits.argmax(1)
            all_preds.extend(preds.tolist())
            all_labels.extend(y.tolist())

    metrics = {
        "accuracy": float(accuracy_score(all_labels, all_preds)),
        "precision_macro": float(precision_score(all_labels, all_preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(all_labels, all_preds, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(all_labels, all_preds, average="macro", zero_division=0)),
    }
    print("\n===== TEST METRICS =====")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    with open(OUTPUTS / "symbol_cnn_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")

    # Plots
    plt.figure(figsize=(8, 5))
    plt.plot(history["accuracy"], label="Training accuracy")
    plt.plot(history["val_accuracy"], label="Validation accuracy")
    plt.title("Symbol CNN: Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUTS / "symbol_cnn_accuracy.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history["loss"], label="Training loss")
    plt.plot(history["val_loss"], label="Validation loss")
    plt.title("Symbol CNN: Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUTS / "symbol_cnn_loss.png", dpi=150)
    plt.close()

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(16, 16))
    ax.imshow(cm, cmap="Blues")
    ax.set_title("Symbol CNN: Test Confusion Matrix")
    tick_labels = [CLASS_INDEX_TO_TOKEN[i] for i in range(NUM_CLASSES)]
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=6)
    ax.set_yticklabels(tick_labels, fontsize=6)
    plt.tight_layout()
    plt.savefig(OUTPUTS / "symbol_cnn_confusion_matrix.png", dpi=150)
    plt.close()

    print("\nDone. Check outputs/ for metrics and plots.")


if __name__ == "__main__":
    main()
