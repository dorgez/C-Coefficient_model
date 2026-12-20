"""OpenEarthMap data: class mapping (8 OEM classes -> 6 project classes) and file I/O.

The merge lives in ONE table (OEM_TO_PROJECT). Change it there and every script,
loss and metric follows, without touching the raw files.
"""
from pathlib import Path

import numpy as np
from scipy import ndimage
import rasterio
import torch
import yaml
from torch.utils.data import Dataset

REPO = Path(__file__).resolve().parents[1]

# ---- OpenEarthMap label values (verified from the files, see docs/data_access.md) ----
OEM_CLASSES = {
    0: "unknown",
    1: "bareland",
    2: "rangeland",
    3: "developed space",
    4: "road",
    5: "tree",
    6: "water",
    7: "agriculture land",
    8: "building",
}

# ---- Project classes ----
# "developed" = OEM "developed space": developed open space, cement OR compacted dirt
# (lots, yards, plazas). It is not pure pavement; see docs/progress.md, 2026-12-01.
PROJECT_CLASSES = ["roof", "road", "developed", "water", "agriculture", "green & soil"]
NUM_CLASSES = len(PROJECT_CLASSES)
IGNORE_INDEX = 255  # unknown pixels: skipped by the loss and the metrics

# Okabe-Ito based colours (colourblind-safe set), assigned by meaning.
CLASS_COLORS = {
    "roof": "#D55E00",          # vermillion
    "road": "#1A1A1A",          # near-black
    "developed": "#A0A0A0",     # grey
    "water": "#0072B2",         # blue
    "agriculture": "#F0E442",   # yellow
    "green & soil": "#009E73",  # bluish green
}

# Impervious surfaces for the impervious fraction. Water is excluded from C.
# "developed" counts as impervious here, but it is partly compacted dirt, so its C
# gets a wide range in configs/runoff_coefficients.yaml.
IMPERVIOUS = {"roof", "road", "developed"}

# The merge table: OEM value -> project class index.
OEM_TO_PROJECT = {
    0: IGNORE_INDEX,
    1: PROJECT_CLASSES.index("green & soil"),  # bareland
    2: PROJECT_CLASSES.index("green & soil"),  # rangeland
    3: PROJECT_CLASSES.index("developed"),     # developed space
    4: PROJECT_CLASSES.index("road"),
    5: PROJECT_CLASSES.index("green & soil"),  # tree
    6: PROJECT_CLASSES.index("water"),
    7: PROJECT_CLASSES.index("agriculture"),   # agriculture land
    8: PROJECT_CLASSES.index("roof"),          # building
}

# Lookup table: index it with a label array to remap every pixel in one step.
# Values not in the table (should never occur) also become IGNORE_INDEX.
_LUT = np.full(256, IGNORE_INDEX, dtype=np.uint8)
for oem_value, project_index in OEM_TO_PROJECT.items():
    _LUT[oem_value] = project_index


def remap_label(oem_label: np.ndarray) -> np.ndarray:
    """Map an OEM label array (values 0-8) to project class indices (0-5, 255 = ignore)."""
    return _LUT[oem_label]


# ---- Paths and file I/O ----
def load_data_config() -> dict:
    return yaml.safe_load((REPO / "configs" / "data.yaml").read_text())


def oem_root() -> Path:
    return REPO / load_data_config()["oem_root"]


def region_of(name: str) -> str:
    """'buenos_aires_12.tif' -> 'buenos_aires'."""
    return name.rsplit("_", 1)[0]


def image_path(name: str) -> Path:
    return oem_root() / region_of(name) / "images" / name


def label_path(name: str) -> Path:
    return oem_root() / region_of(name) / "labels" / name


def read_image(name: str) -> np.ndarray:
    """RGB image as (H, W, 3) uint8."""
    with rasterio.open(image_path(name)) as src:
        return src.read().transpose(1, 2, 0)


def read_label(name: str) -> np.ndarray:
    """Project-class label as (H, W) uint8."""
    with rasterio.open(label_path(name)) as src:
        return remap_label(src.read(1))


def read_split(split: str) -> list[str]:
    """File names of our split ('train', 'val' or 'test'), from splits/<split>.txt."""
    return (REPO / "splits" / f"{split}.txt").read_text().split()


# ---- PyTorch dataset over the .npy cache (made by scripts/cache_tiles.py) ----

# Each resolution has its own cache and stats. Experiment configs pick one with
#   data: {cache: data/cache_1m, norm_stats: configs/norm_stats_1m.yaml}
# None = the native-resolution defaults below.
DEFAULT_NORM_STATS = "configs/norm_stats.yaml"


def cache_dir(cache: str | None = None) -> Path:
    return REPO / (cache or load_data_config()["cache_dir"])


def load_cached(name: str, mmap: bool = True,
                cache: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(image (H, W, 3) uint8, label (H, W) uint8) from the cache. mmap reads only what is used."""
    stem, root = Path(name).stem, cache_dir(cache)
    mode = "r" if mmap else None
    return (np.load(root / "images" / f"{stem}.npy", mmap_mode=mode),
            np.load(root / "labels" / f"{stem}.npy", mmap_mode=mode))


def load_norm_stats(path: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    stats = yaml.safe_load((REPO / (path or DEFAULT_NORM_STATS)).read_text())
    return np.array(stats["mean"], np.float32), np.array(stats["std"], np.float32)


def normalize(img: np.ndarray, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 -> (3, H, W) float tensor, scaled to [0, 1] then standardised."""
    x = (np.asarray(img, dtype=np.float32) / 255.0 - mean) / std
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


# YIQ: Y = brightness, (I, Q) = colour. Rotating (I, Q) shifts the hue without changing brightness.
_RGB2YIQ = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
_YIQ2RGB = np.linalg.inv(_RGB2YIQ)


def _uniform(spread: float) -> float:
    """Random factor in [1 - spread, 1 + spread], from torch's RNG (reproducible per worker)."""
    return 1.0 + spread * (2 * float(torch.rand(1)) - 1)


def color_jitter(img: np.ndarray, cfg: dict) -> np.ndarray:
    """Random photometric changes that mimic differences between cameras, years and seasons.
    cfg keys (all optional, 0 = off): brightness, contrast, saturation, channel_gain (per-band
    gain = colour cast / white balance), hue (max rotation as a fraction of a full turn).
    (H, W, 3) uint8 -> (H, W, 3) uint8."""
    x = img.astype(np.float32) / 255.0
    gray = x @ _RGB2YIQ[0].astype(np.float32)                        # (H, W) brightness
    x = x * np.array([_uniform(cfg.get("channel_gain", 0)) for _ in range(3)], np.float32)
    x = x * _uniform(cfg.get("brightness", 0))
    x = (x - gray.mean()) * _uniform(cfg.get("contrast", 0)) + gray.mean()
    gray = x @ _RGB2YIQ[0].astype(np.float32)
    x = gray[..., None] + (x - gray[..., None]) * _uniform(cfg.get("saturation", 0))
    if cfg.get("hue", 0):
        a = 2 * np.pi * cfg["hue"] * (2 * float(torch.rand(1)) - 1)
        rot = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        x = x @ (_YIQ2RGB @ rot @ _RGB2YIQ).T.astype(np.float32)
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)


def degrade(img: np.ndarray, cfg: dict) -> np.ndarray:
    """Make a crop look like an older, softer photo: with probability p, Gaussian blur with
    sigma drawn from [sigma_min, sigma_max] pixels, then Gaussian noise with std up to `noise`
    (on the 0-1 scale). sigma 0.45 at 1 m turns a typical OEM tile into the sharpness of the
    2003 GovMap orthophoto (measured 2026-12-01). (H, W, 3) uint8 -> (H, W, 3) uint8."""
    if float(torch.rand(1)) >= cfg.get("p", 0.5):
        return img
    lo, hi = cfg.get("sigma_min", 0.3), cfg.get("sigma_max", 1.0)
    sigma = lo + (hi - lo) * float(torch.rand(1))
    x = ndimage.gaussian_filter(img.astype(np.float32) / 255.0, (sigma, sigma, 0))
    if cfg.get("noise", 0):
        std = cfg["noise"] * float(torch.rand(1))
        x = x + std * torch.randn(x.shape).numpy()
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)


class TrainCrops(Dataset):
    """One random crop per tile per epoch, with flips and 90-degree rotations.

    Randomness uses torch's RNG: DataLoader seeds it per worker from the global seed,
    so runs are reproducible (numpy's global RNG is not reseeded per worker on Windows).
    """

    def __init__(self, names: list[str], crop: int, augment: bool,
                 cache: str | None = None, norm_stats: str | None = None,
                 color_jitter: dict | None = None, degrade: dict | None = None):
        self.names, self.crop, self.augment, self.cache = names, crop, augment, cache
        self.jitter, self.degrade = color_jitter, degrade  # None = off
        self.mean, self.std = load_norm_stats(norm_stats)

    def __len__(self) -> int:
        return len(self.names)

    def _randint(self, high: int) -> int:
        return int(torch.randint(high, (1,)))

    def __getitem__(self, i: int):
        img, lbl = load_cached(self.names[i], cache=self.cache)
        h, w = lbl.shape
        c = self.crop
        y0, x0 = self._randint(max(h - c, 0) + 1), self._randint(max(w - c, 0) + 1)
        img = np.asarray(img[y0:y0 + c, x0:x0 + c])
        lbl = np.asarray(lbl[y0:y0 + c, x0:x0 + c])
        if img.shape[0] < c or img.shape[1] < c:  # small tiles: pad, padded pixels ignored
            ph, pw = c - img.shape[0], c - img.shape[1]
            img = np.pad(img, ((0, ph), (0, pw), (0, 0)))
            lbl = np.pad(lbl, ((0, ph), (0, pw)), constant_values=IGNORE_INDEX)

        if self.augment:  # top-down imagery has no "up": all 8 flips/rotations are valid
            if self._randint(2):
                img, lbl = img[:, ::-1], lbl[:, ::-1]
            if self._randint(2):
                img, lbl = img[::-1], lbl[::-1]
            k = self._randint(4)
            img, lbl = np.rot90(img, k), np.rot90(lbl, k)
        if self.jitter:
            img = color_jitter(np.ascontiguousarray(img), self.jitter)
        if self.degrade:
            img = degrade(np.ascontiguousarray(img), self.degrade)

        return normalize(img, self.mean, self.std), torch.from_numpy(lbl.astype(np.int64))
