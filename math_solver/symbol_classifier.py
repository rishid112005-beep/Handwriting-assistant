"""
CNN for classifying a single 32x32 handwritten math symbol crop.
Same Conv-Pool-Conv-Pool-Dense-Dropout-Dense shape that hit 99%+ on MNIST,
rewritten in PyTorch (see train_symbol_cnn.py for training).
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_solver.labels import CLASS_INDEX_TO_TOKEN, NUM_CLASSES

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "symbol_cnn.pt"


class SymbolCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)   # 32x32 -> 30x30
        self.pool1 = nn.MaxPool2d(2)                    # -> 15x15
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)  # -> 13x13
        self.pool2 = nn.MaxPool2d(2)                    # -> 6x6
        self.fc1 = nn.Linear(64 * 6 * 6, 128)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)  # logits


_loaded_model = None


def load_model(device: str = "cpu") -> SymbolCNN:
    global _loaded_model
    if _loaded_model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run train_symbol_cnn.py first."
            )
        model = SymbolCNN()
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        _loaded_model = model
    return _loaded_model


def predict_crop(crop_28_or_32: np.ndarray, device: str = "cpu"):
    """
    crop: a grayscale numpy array, values 0..1 or 0..255, roughly square,
    already center-padded to 32x32 by the caller (segmentation.py).
    Returns (token, confidence_float) -- token is one of "0".."9","+","-","*","/".
    """
    model = load_model(device)
    arr = crop_28_or_32.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0]
        class_idx = int(torch.argmax(probs).item())
        confidence = float(probs[class_idx].item())
    return CLASS_INDEX_TO_TOKEN[class_idx], confidence
