"""Full-tile evaluation of a segmentation network (used by train.py, later for test / Israel)."""
import numpy as np
import torch
import torch.nn.functional as F

from src.data import (IGNORE_INDEX, IMPERVIOUS, NUM_CLASSES, PROJECT_CLASSES, load_cached,
                      load_norm_stats, normalize)
from src.metrics import (confusion_matrix, fraction_error_summary, impervious_fraction,
                         segmentation_summary)

IMPERVIOUS_IDS = [PROJECT_CLASSES.index(c) for c in IMPERVIOUS]


@torch.no_grad()
def predict_tile(model: torch.nn.Module, img: np.ndarray, mean, std, device) -> np.ndarray:
    """(H, W, 3) uint8 -> (H, W) uint8 class map. Pads to a multiple of 16 (U-Net needs it)."""
    x = normalize(img, mean, std).unsqueeze(0).to(device)
    h, w = x.shape[-2:]
    ph, pw = (-h) % 16, (-w) % 16
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    logits = model(x)[..., :h, :w]
    return logits.argmax(1)[0].byte().cpu().numpy()


@torch.no_grad()
def evaluate_tiles(model: torch.nn.Module, names: list[str], device, cache: str | None = None,
                   norm_stats: str | None = None) -> tuple[dict, np.ndarray]:
    model.eval()
    mean, std = load_norm_stats(norm_stats)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    true_fracs, pred_fracs = [], []
    for name in names:
        img, lbl = load_cached(name, mmap=False, cache=cache)
        pred = predict_tile(model, img, mean, std, device)
        cm += confusion_matrix(lbl, pred, NUM_CLASSES, IGNORE_INDEX)
        valid = lbl != IGNORE_INDEX
        true_fracs.append(impervious_fraction(lbl, IMPERVIOUS_IDS, valid))
        pred_fracs.append(impervious_fraction(pred, IMPERVIOUS_IDS, valid))
    metrics = segmentation_summary(cm, PROJECT_CLASSES, IMPERVIOUS_IDS)
    metrics.update(fraction_error_summary(np.array(true_fracs), np.array(pred_fracs)))
    return metrics, cm
