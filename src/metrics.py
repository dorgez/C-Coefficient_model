"""Segmentation and decision metrics, shared by the baseline and the U-Net.

Everything is derived from one confusion matrix (rows = true class, cols = predicted),
so per-class IoU, mIoU and binary impervious IoU always agree with each other.
"""
import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int,
                     ignore_index: int = 255) -> np.ndarray:
    """Count (true, pred) pairs over all pixels whose true label is not ignored."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    keep = y_true != ignore_index
    pairs = y_true[keep].astype(np.int64) * num_classes + y_pred[keep]
    return np.bincount(pairs, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def iou_per_class(cm: np.ndarray) -> np.ndarray:
    """IoU = TP / (TP + FP + FN). NaN for a class absent from both truth and prediction."""
    tp = np.diag(cm).astype(float)
    union = cm.sum(axis=0) + cm.sum(axis=1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, tp / union, np.nan)


def collapse(cm: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    """Merge classes into groups, e.g. [[pervious ids], [impervious ids]] -> 2x2 matrix."""
    out = np.zeros((len(groups), len(groups)), dtype=cm.dtype)
    for i, gi in enumerate(groups):
        for j, gj in enumerate(groups):
            out[i, j] = cm[np.ix_(gi, gj)].sum()
    return out


def segmentation_summary(cm: np.ndarray, class_names: list[str],
                         impervious_ids: list[int]) -> dict:
    ious = iou_per_class(cm)
    pervious_ids = [i for i in range(len(class_names)) if i not in impervious_ids]
    binary = collapse(cm, [pervious_ids, impervious_ids])
    return {
        "mIoU": float(np.nanmean(ious)),
        "pixel_acc": float(np.diag(cm).sum() / cm.sum()),
        "impervious_IoU": float(iou_per_class(binary)[1]),
        **{f"IoU_{name}": float(v) for name, v in zip(class_names, ious)},
    }


def impervious_fraction(labels: np.ndarray, impervious_ids: list[int],
                        valid: np.ndarray) -> float:
    """Share of valid pixels that are impervious."""
    return float(np.isin(labels[valid], impervious_ids).mean()) if valid.any() else np.nan


def fraction_error_summary(true_fracs: np.ndarray, pred_fracs: np.ndarray,
                           prefix: str = "imp_frac") -> dict:
    """MAE, bias and RMSE of a per-tile fraction. Bias > 0 means the model overestimates."""
    err = np.asarray(pred_fracs) - np.asarray(true_fracs)
    err = err[~np.isnan(err)]
    return {f"{prefix}_MAE": float(np.abs(err).mean()),
            f"{prefix}_bias": float(err.mean()),
            f"{prefix}_RMSE": float(np.sqrt((err ** 2).mean()))}
