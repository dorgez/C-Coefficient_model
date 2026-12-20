"""Losses: plain CE (v1), class-weighted CE and CE + Dice (class-imbalance ablation)."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.data import IGNORE_INDEX, NUM_CLASSES, load_cached, read_split


def class_frequencies(split: str = "train", cache: str | None = None) -> np.ndarray:
    """Share of labelled pixels per class in a split (read from the .npy cache)."""
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for name in read_split(split):
        _, lbl = load_cached(name, cache=cache)
        counts += np.bincount(np.asarray(lbl).ravel(), minlength=256)[:NUM_CLASSES]
    return counts / counts.sum()


def class_weights(freq: np.ndarray, power: float) -> torch.Tensor:
    """w_c = freq_c ** -power, scaled so the average weight per pixel is 1.

    power 1 = full inverse frequency, 0.5 = inverse square root (milder), 0 = no weighting.
    """
    w = freq ** -power
    w = w / (w * freq).sum()
    return torch.tensor(w, dtype=torch.float32)


class DiceLoss(nn.Module):
    """Soft multi-class Dice: 1 - mean over classes of 2|P*T| / (|P| + |T|), on valid pixels.

    Each class counts equally whatever its size, which helps rare classes (water, road).
    """

    def __init__(self, ignore_index: int = IGNORE_INDEX, smooth: float = 1.0):
        super().__init__()
        self.ignore_index, self.smooth = ignore_index, smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = (target != self.ignore_index).unsqueeze(1)                # (N, 1, H, W)
        probs = logits.softmax(dim=1) * valid
        onehot = F.one_hot(target.clamp(max=logits.shape[1] - 1) * valid.squeeze(1),
                           logits.shape[1]).permute(0, 3, 1, 2) * valid  # (N, C, H, W)
        dims = (0, 2, 3)  # sum over batch and pixels: one Dice score per class
        inter = (probs * onehot).sum(dims)
        denom = probs.sum(dims) + onehot.sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        return 1 - dice.mean()


class CEPlusDice(nn.Module):
    def __init__(self):
        super().__init__()
        self.ignore_index = IGNORE_INDEX
        self.ce = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.ce(logits, target) + self.dice(logits, target)


def build_loss(cfg: dict, log=print) -> nn.Module:
    t = cfg["train"]
    name = t["loss"]
    if name == "ce":
        # Unknown / padded pixels (255) contribute nothing to the loss or its gradient.
        return nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    if name == "wce":
        w = class_weights(class_frequencies(t["split"], cfg["data"].get("cache")),
                          t["weight_power"])
        log("Class weights: " + ", ".join(f"{v:.2f}" for v in w.tolist()))
        return nn.CrossEntropyLoss(weight=w.cuda(), ignore_index=IGNORE_INDEX)
    if name == "ce_dice":
        return CEPlusDice()
    raise ValueError(f"unknown loss '{name}'")
