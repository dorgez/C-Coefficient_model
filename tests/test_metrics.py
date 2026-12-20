import numpy as np

from src.data import IGNORE_INDEX, remap_label
from src.metrics import (collapse, confusion_matrix, fraction_error_summary, iou_per_class,
                         segmentation_summary)


def test_confusion_matrix_ignores_unknown():
    y_true = np.array([0, 0, 1, 1, IGNORE_INDEX])
    y_pred = np.array([0, 1, 1, 1, 0])
    cm = confusion_matrix(y_true, y_pred, num_classes=2)
    assert cm.tolist() == [[1, 1], [0, 2]]


def test_iou_by_hand():
    cm = np.array([[1, 1], [0, 2]])
    # class 0: TP 1, FP 0, FN 1 -> 1/2 ; class 1: TP 2, FP 1, FN 0 -> 2/3
    assert np.allclose(iou_per_class(cm), [0.5, 2 / 3])


def test_collapse_to_binary():
    cm = np.arange(9).reshape(3, 3)
    binary = collapse(cm, [[0], [1, 2]])
    assert binary.tolist() == [[0, 3], [9, 24]]
    assert binary.sum() == cm.sum()


def test_summary_perfect_prediction():
    y = np.array([0, 1, 2, 2])
    s = segmentation_summary(confusion_matrix(y, y, 3), ["a", "b", "c"], impervious_ids=[2])
    assert s["mIoU"] == 1.0 and s["impervious_IoU"] == 1.0


def test_fraction_bias_sign():
    s = fraction_error_summary(np.array([0.4, 0.5]), np.array([0.5, 0.6]))
    assert np.isclose(s["imp_frac_bias"], 0.1) and np.isclose(s["imp_frac_MAE"], 0.1)


def test_remap_label():
    oem = np.arange(9, dtype=np.uint8)
    # 0 unknown, 1 bare, 2 range, 3 developed, 4 road, 5 tree, 6 water, 7 agri, 8 building
    assert remap_label(oem).tolist() == [255, 5, 5, 2, 1, 5, 3, 4, 0]


def test_dice_perfect_and_ignore():
    import torch
    from src.losses import DiceLoss
    target = torch.tensor([[[0, 1], [2, IGNORE_INDEX]]])
    logits = torch.full((1, 3, 2, 2), -20.0)
    for c, (i, j) in zip([0, 1, 2], [(0, 0), (0, 1), (1, 0)]):
        logits[0, c, i, j] = 20.0
    logits[0, 0, 1, 1] = 20.0  # wrong guess on an ignored pixel must not matter
    assert DiceLoss()(logits, target).item() < 1e-3


def test_class_weights_mean_one():
    from src.losses import class_weights
    freq = np.array([0.5, 0.3, 0.2])
    w = class_weights(freq, 0.5).numpy()
    assert np.isclose((w * freq).sum(), 1.0) and w[2] > w[0]
