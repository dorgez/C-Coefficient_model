"""Classical baseline: pixel-wise Random Forest on colour and texture features.

Every deep-learning number in this project is compared against this model.
Run: uv run python -m src.baselines configs/experiments/rf_baseline.yaml
"""
import sys
import time

import joblib
import numpy as np
from matplotlib.colors import rgb_to_hsv
from scipy.ndimage import sobel, uniform_filter
from sklearn.ensemble import RandomForestClassifier

from src.data import (IGNORE_INDEX, IMPERVIOUS, NUM_CLASSES, PROJECT_CLASSES, read_image,
                      read_label, read_split)
from src.metrics import (confusion_matrix, fraction_error_summary, impervious_fraction,
                         segmentation_summary)
from src.utils import finish_run, load_config, set_seed, start_run

IMPERVIOUS_IDS = [PROJECT_CLASSES.index(c) for c in IMPERVIOUS]


# ---------------------------------------------------------------- features
def feature_names(windows: list[int]) -> list[str]:
    names = ["R", "G", "B", "H", "S", "V", "ExG", "sobel"]
    for w in windows:
        names += [f"mean{w}", f"std{w}"]
    return names


def pixel_features(img: np.ndarray, windows: list[int]) -> np.ndarray:
    """(H, W, 3) uint8 image -> (H*W, F) float32 feature matrix, one row per pixel.

    - R, G, B and H, S, V: colour.
    - ExG = (2G - R - B) / (R + G + B): excess-green index, high for vegetation.
    - sobel: edge strength of the grey image (roof and road edges).
    - local mean / std of grey in w x w windows: texture (smooth roof vs rough tree).
    """
    rgb = img.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hsv = rgb_to_hsv(rgb)
    exg = (2 * g - r - b) / (r + g + b + 1e-6)
    grey = rgb.mean(axis=2)
    edges = np.hypot(sobel(grey, axis=0), sobel(grey, axis=1))

    feats = [r, g, b, hsv[..., 0], hsv[..., 1], hsv[..., 2], exg, edges]
    for w in windows:
        mean = uniform_filter(grey, w)
        sq_mean = uniform_filter(grey ** 2, w)
        feats += [mean, np.sqrt(np.clip(sq_mean - mean ** 2, 0, None))]
    return np.stack(feats, axis=-1).reshape(-1, len(feats)).astype(np.float32)


# ---------------------------------------------------------------- sampling
def sample_balanced(name: str, per_class: int, windows: list[int], seed: int):
    """Up to `per_class` random pixels of every class present in this tile."""
    rng = np.random.default_rng(seed)
    label = read_label(name).ravel()
    X = pixel_features(read_image(name), windows)
    idx = []
    for c in range(NUM_CLASSES):
        where = np.flatnonzero(label == c)
        if where.size:
            idx.append(rng.choice(where, size=min(per_class, where.size), replace=False))
    idx = np.concatenate(idx)
    return X[idx], label[idx]


def sample_uniform(name: str, n: int, windows: list[int], seed: int):
    """n uniform random pixels (unknown pixels kept; metrics drop them)."""
    rng = np.random.default_rng(seed)
    label = read_label(name).ravel()
    idx = rng.choice(label.size, size=min(n, label.size), replace=False)
    return pixel_features(read_image(name), windows)[idx], label[idx]


# ---------------------------------------------------------------- train / evaluate
def train_rf(cfg: dict) -> RandomForestClassifier:
    t = cfg["train"]
    names = read_split(t["split"])
    windows = cfg["features"]["windows"]
    parts = joblib.Parallel(n_jobs=t["n_jobs"])(
        joblib.delayed(sample_balanced)(n, t["pixels_per_class_per_image"], windows,
                                        cfg["seed"] * 100_000 + i)
        for i, n in enumerate(names))
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    print(f"Training pixels: {len(y):,} | per class: "
          + ", ".join(f"{c} {np.sum(y == i):,}" for i, c in enumerate(PROJECT_CLASSES)))

    rf = RandomForestClassifier(n_estimators=t["n_estimators"], max_depth=t["max_depth"],
                                min_samples_leaf=t["min_samples_leaf"], n_jobs=t["n_jobs"],
                                random_state=cfg["seed"])
    start = time.perf_counter()
    rf.fit(X, y)
    print(f"RF fit: {time.perf_counter() - start:.0f} s")
    return rf


def evaluate_rf(rf: RandomForestClassifier, cfg: dict) -> tuple[dict, np.ndarray]:
    e = cfg["eval"]
    windows = cfg["features"]["windows"]
    names = read_split(e["split"])
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    true_fracs, pred_fracs = [], []
    for i, name in enumerate(names):
        X, y = sample_uniform(name, e["pixels_per_image"], windows, cfg["seed"] * 100_000 + i)
        pred = rf.predict(X).astype(np.uint8)
        cm += confusion_matrix(y, pred, NUM_CLASSES, IGNORE_INDEX)
        valid = y != IGNORE_INDEX
        true_fracs.append(impervious_fraction(y, IMPERVIOUS_IDS, valid))
        pred_fracs.append(impervious_fraction(pred, IMPERVIOUS_IDS, valid))
    metrics = segmentation_summary(cm, PROJECT_CLASSES, IMPERVIOUS_IDS)
    metrics.update(fraction_error_summary(np.array(true_fracs), np.array(pred_fracs)))
    return metrics, cm


def save_prediction_figure(rf: RandomForestClassifier, cfg: dict, path) -> None:
    """Image / truth / RF prediction for a few full val tiles (contains imagery: local only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from src.data import CLASS_COLORS

    names = read_split(cfg["eval"]["split"])
    names = list(np.random.default_rng(cfg["seed"]).choice(names, cfg["eval"]["figure_tiles"],
                                                           replace=False))
    cmap = ListedColormap([CLASS_COLORS[c] for c in PROJECT_CLASSES])
    fig, axes = plt.subplots(len(names), 3, figsize=(10, 3.4 * len(names)))
    for row, name in zip(axes, names):
        img = read_image(name)
        truth = read_label(name).astype(float)
        truth[truth == IGNORE_INDEX] = np.nan
        pred = rf.predict(pixel_features(img, cfg["features"]["windows"])).reshape(img.shape[:2])
        for ax, data, title in zip(row, [img, truth, pred], [name, "label", "RF prediction"]):
            if data is img:
                ax.imshow(img)
            else:
                ax.imshow(data, cmap=cmap, vmin=-0.5, vmax=NUM_CLASSES - 0.5,
                          interpolation="nearest")
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.legend(handles=[Patch(color=CLASS_COLORS[c], label=c) for c in PROJECT_CLASSES],
               ncol=6, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    run_dir = start_run(cfg)
    print(f"Run: {run_dir.name}")

    rf = train_rf(cfg)
    importances = sorted(zip(feature_names(cfg["features"]["windows"]), rf.feature_importances_),
                         key=lambda kv: -kv[1])
    print("Feature importance:", ", ".join(f"{n} {v:.2f}" for n, v in importances))

    start = time.perf_counter()
    metrics, cm = evaluate_rf(rf, cfg)
    print(f"Evaluation on {cfg['eval']['split']}: {time.perf_counter() - start:.0f} s")
    np.save(run_dir / "confusion_matrix.npy", cm)
    finish_run(run_dir, cfg, metrics)
    for k, v in metrics.items():
        print(f"  {k:22s} {v:.3f}")

    joblib.dump(rf, run_dir / "rf.joblib", compress=3)
    save_prediction_figure(rf, cfg, run_dir / "predictions.png")
    print(f"Saved model, confusion matrix and figure in {run_dir}")


if __name__ == "__main__":
    main(sys.argv[1])
