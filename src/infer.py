"""Inference on GovMap exports: PNG + PGW pictures -> 1 m class map (GeoTIFF) + area table.

Steps:
  1. read each export: RGB, a "valid" mask (GovMap footer, date box and logo masked out) and
     its position from the .pgw world file (Israeli TM Grid, EPSG:2039, metres);
  2. resample every export onto ONE shared grid of exactly 1 x 1 m pixels and stitch them
     (overlaps: the first valid picture wins, so a logo hidden in one export is filled by the
     next). Exact pixel alignment between exports or years is not needed;
  3. sliding-window prediction (overlapping windows, averaged probabilities);
  4. write classes.tif (QGIS-ready, nodata 255), areas.csv (m2 per class) and preview.png.

Israel outputs stay local (outputs/ is gitignored): see docs/data_access.md.
Run: uv run python -m src.infer data/raw/israel/<folder> --run outputs/runs/<1m run> [--device cpu]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402
from rasterio.crs import CRS  # noqa: E402
from rasterio.transform import Affine  # noqa: E402
from rasterio.warp import Resampling, reproject  # noqa: E402
from scipy import ndimage  # noqa: E402

from src.data import (CLASS_COLORS, IGNORE_INDEX, IMPERVIOUS, NUM_CLASSES, PROJECT_CLASSES,  # noqa: E402
                      REPO, load_norm_stats, normalize)
from src.model import UNet  # noqa: E402

ITM = CRS.from_epsg(2039)  # Israeli TM Grid; GovMap .pgw files are in it but store no CRS
GSD = 1.0                  # output pixel size in metres (the 1 m model's training resolution)

# GovMap overlays, in screen pixels, measured on a 1084 x 663 export (2026-12-01). They sit
# on top of the photo at fixed screen positions, so they are masked, not cropped.
DATE_BOX = (230, 50)       # (width, height) at the bottom-left corner of the map area
LOGO = (150, 60)           # (width, height) at the bottom-right corner of the map area


# ---- 1. read one export ------------------------------------------------------------------

def read_world_file(pgw: Path) -> Affine:
    """A .pgw holds 6 numbers: x size, 2 rotations, y size (negative), x and y of the
    CENTRE of the top-left pixel. rasterio wants the top-left CORNER, so shift half a pixel."""
    a, d, b, e, c, f = (float(v) for v in pgw.read_text().split())
    return Affine(a, b, c - a / 2 - b / 2, d, e, f - d / 2 - e / 2)


def footer_rows(rgb: np.ndarray, max_gap: int = 12, scan: int = 80) -> int:
    """Height of GovMap's white text strip at the bottom (30 rows in every export so far):
    the highest row, from the bottom up, where more than half of the pixels are near-white.
    In narrow exports (about 800 px) the text line fills so much of its rows that they fall
    below one half, so gaps of up to `max_gap` rows inside the strip are bridged. Aerial
    photos never have mostly-white rows."""
    white = (rgb > 235).all(-1).mean(1) > 0.5
    n = gap = 0
    for k in range(min(len(white), scan)):
        if white[-1 - k]:
            n, gap = k + 1, 0
        else:
            gap += 1
            if gap > max_gap:
                break
    return n


def broken_tiles(rgb: np.ndarray, win: int = 31) -> np.ndarray:
    """Pixels of map tiles GovMap did not draw properly, found as patches (win x win window):
      - never loaded: mostly pure black;
      - half-decoded: pure-yellow speckle, or black-and-white speckle (most pixels have every
        band clipped to <20 or >235, with some pure black among them).
    A real 1 m photo has small black shadows and white roofs without black speckle, so it is
    left alone. Patches are grown by 8 px to drop their ragged rims.
    Not caught: grey "ghost" placeholders and tiles from another year (seen in exports taken
    while GovMap was still loading). A flat-texture test also hit smooth farm fields, so it is
    not used; exports with any broken tiles are skipped whole by scripts/city_map.py."""
    rgbi = rgb.astype(np.int16)
    black = (rgbi.max(-1) < 15).astype(np.float32)
    yellow = ((rgbi[..., 0] > 245) & (rgbi[..., 1] > 245) & (rgbi[..., 2] < 90)).astype(np.float32)
    extreme = ((rgbi < 20) | (rgbi > 235)).all(-1).astype(np.float32)
    share = lambda m: ndimage.uniform_filter(m, win)  # noqa: E731
    black_share = share(black)
    bad = (black_share > 0.6) | (share(yellow) > 0.15) | ((share(extreme) > 0.5) & (black_share > 0.05))
    return ndimage.binary_dilation(bad, iterations=8) if bad.any() else bad


def read_export(png: Path) -> tuple[np.ndarray, np.ndarray, Affine]:
    """-> RGB (H, W, 3) uint8, valid (H, W) bool, transform. Footer rows are cut off;
    the date box, the logo and broken map tiles are marked invalid."""
    rgb = np.asarray(Image.open(png).convert("RGB"))
    rgb = rgb[: rgb.shape[0] - footer_rows(rgb)]
    h, w = rgb.shape[:2]
    valid = ~broken_tiles(rgb)
    valid[h - DATE_BOX[1]:, :DATE_BOX[0]] = False
    valid[h - LOGO[1]:, w - LOGO[0]:] = False
    return rgb, valid, read_world_file(png.with_suffix(".pgw"))


# ---- 2. stitch onto one 1 m grid ----------------------------------------------------------

def mosaic(pngs: list[Path]) -> tuple[np.ndarray, np.ndarray, Affine]:
    """Resample all exports to a shared 1 m grid snapped to whole metres, first valid wins."""
    exports = [read_export(p) for p in pngs]
    corners = []
    for rgb, _, t in exports:
        h, w = rgb.shape[:2]
        corners += [t * (0, 0), t * (w, h)]
    xs, ys = zip(*corners)
    x0, y1 = np.floor(min(xs)), np.ceil(max(ys))
    width, height = int(np.ceil(max(xs)) - x0), int(y1 - np.floor(min(ys)))
    grid = Affine(GSD, 0, x0, 0, -GSD, y1)

    out_rgb = np.zeros((3, height, width), np.uint8)
    out_valid = np.zeros((height, width), bool)
    for rgb, valid, t in exports:
        band = np.zeros((3, height, width), np.uint8)
        reproject(np.moveaxis(rgb, -1, 0), band, src_transform=t, src_crs=ITM,
                  dst_transform=grid, dst_crs=ITM, resampling=Resampling.bilinear)
        ok = np.zeros((height, width), np.uint8)
        reproject(valid.astype(np.uint8), ok, src_transform=t, src_crs=ITM,
                  dst_transform=grid, dst_crs=ITM, resampling=Resampling.nearest)
        new = (ok == 1) & ~out_valid
        out_rgb[:, new] = band[:, new]
        out_valid |= new
    return np.moveaxis(out_rgb, 0, -1), out_valid, grid


# ---- 3. colour matching (optional) ---------------------------------------------------------

def match_colors(rgb: np.ndarray, valid: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Shift and stretch each band so the picture's mean and spread equal the training data's.
    Removes a global colour cast (old film, season, camera). Caveat: a scene that really is
    greener or browner than the training average is pushed towards the average too."""
    x = rgb.astype(np.float32) / 255.0
    m, s = x[valid].mean(0), x[valid].std(0) + 1e-6
    x = (x - m) / s * std + mean
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)


# ---- 4. predict ----------------------------------------------------------------------------

def load_run(run_dir: Path, device) -> tuple[UNet, np.ndarray, np.ndarray]:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = UNet(num_classes=NUM_CLASSES, base=cfg["model"]["base"]).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    mean, std = load_norm_stats(cfg["data"].get("norm_stats"))  # same stats as in training
    return model.eval(), mean, std


class Ensemble(torch.nn.Module):
    """Several trained runs used as one model: each pixel gets the mean of their class
    probabilities. forward() returns log-probabilities, so code that applies softmax() or
    argmax() to a model's output works unchanged (softmax of log p gives p back)."""

    def __init__(self, models: list[torch.nn.Module]):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.stack([m(x).softmax(1) for m in self.models]).mean(0)
        return p.clamp_min(1e-8).log()


def load_runs(run_dirs: list[Path], device) -> tuple[torch.nn.Module, np.ndarray, np.ndarray]:
    """One run -> its model; several runs -> their Ensemble. All runs must share the input
    normalization, because one normalized picture is fed to every model."""
    loaded = [load_run(Path(d), device) for d in run_dirs]
    mean, std = loaded[0][1], loaded[0][2]
    for _, m, s in loaded[1:]:
        if not (np.allclose(m, mean) and np.allclose(s, std)):
            raise ValueError("these runs were trained with different normalization stats")
    models = [m for m, _, _ in loaded]
    return (models[0] if len(models) == 1 else Ensemble(models).eval()), mean, std


def _starts(n: int, win: int, step: int) -> list[int]:
    """Window start positions covering 0..n, the last one flush with the end."""
    s = list(range(0, n - win + 1, step))
    return s if s[-1] == n - win else s + [n - win]


@torch.no_grad()
def predict_large(model, rgb, mean, std, device, window: int = 512, overlap: int = 64) -> np.ndarray:
    """Sliding window over an image of any size. Overlapping windows are averaged, so tile
    edges (where the network sees little context) do not leave seams."""
    x = normalize(rgb, mean, std)
    h, w = x.shape[1:]
    # pad with 0 (= the mean colour after normalising) to >= window and a multiple of 16
    H, W = max(window, -(-h // 16) * 16), max(window, -(-w // 16) * 16)
    x = F.pad(x, (0, W - w, 0, H - h))
    probs = torch.zeros((NUM_CLASSES, H, W))
    hits = torch.zeros((H, W))
    step = window - overlap
    for y0 in _starts(H, window, step):
        for x0 in _starts(W, window, step):
            tile = x[:, y0:y0 + window, x0:x0 + window].unsqueeze(0).to(device)
            probs[:, y0:y0 + window, x0:x0 + window] += model(tile).softmax(1)[0].cpu()
            hits[y0:y0 + window, x0:x0 + window] += 1
    return (probs / hits).argmax(0)[:h, :w].byte().numpy()


# ---- 5. outputs ----------------------------------------------------------------------------

def write_geotiff(path: Path, classes: np.ndarray, transform: Affine) -> None:
    with rasterio.open(path, "w", driver="GTiff", height=classes.shape[0], width=classes.shape[1],
                       count=1, dtype="uint8", crs=ITM, transform=transform, nodata=IGNORE_INDEX,
                       compress="deflate") as dst:
        dst.write(classes, 1)
        dst.write_colormap(1, {i: tuple(int(CLASS_COLORS[c][k:k + 2], 16) for k in (1, 3, 5))
                               for i, c in enumerate(PROJECT_CLASSES)})


def area_table(classes: np.ndarray, pixel_area_m2: float) -> pd.DataFrame:
    """Area per class in m2, share of the mapped (valid) area. Water is listed but is
    excluded from the impervious share, as in the runoff calculation."""
    counts = np.bincount(classes.ravel(), minlength=256)[:NUM_CLASSES]
    df = pd.DataFrame({"class": PROJECT_CLASSES, "pixels": counts})
    df["area_m2"] = df.pixels * pixel_area_m2
    df["share"] = df.pixels / counts.sum()
    df["impervious"] = df["class"].isin(IMPERVIOUS)
    return df


def save_preview(path: Path, rgb, valid, classes, title: str, input_note: str = "") -> None:
    cmap = ListedColormap([CLASS_COLORS[c] for c in PROJECT_CLASSES])
    shown = np.ma.masked_equal(classes, IGNORE_INDEX)
    fig, axes = plt.subplots(1, 2, figsize=(14, 14 * rgb.shape[0] / rgb.shape[1] / 2 + 1.2))
    axes[0].imshow(np.where(valid[..., None], rgb, 255))
    axes[0].set_title(f"Input{input_note} (1 m, masked overlays in white)")
    axes[1].imshow(shown, cmap=cmap, vmin=0, vmax=NUM_CLASSES - 1, interpolation="nearest")
    axes[1].set_title("Predicted classes")
    for ax in axes:
        ax.set_axis_off()
    fig.legend(handles=[Patch(color=CLASS_COLORS[c], label=c) for c in PROJECT_CLASSES],
               loc="lower center", ncol=NUM_CLASSES, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def find_exports(folder: Path) -> list[Path]:
    return sorted(q for q in folder.glob("*.png") if q.with_suffix(".pgw").exists())


def run_folder(folder: Path, out: Path, model, mean, std, device, color: str = "none",
               title: str | None = None) -> pd.DataFrame:
    """All exports in one folder -> classes.tif, areas.csv, preview.png in `out`. Returns areas."""
    pngs = find_exports(folder)
    if not pngs:
        raise SystemExit(f"no .png with a matching .pgw in {folder}")
    out.mkdir(parents=True, exist_ok=True)
    rgb, valid, grid = mosaic(pngs)
    print(f"{folder}: {len(pngs)} export(s) -> mosaic {rgb.shape[1]} x {rgb.shape[0]} px "
          f"at {GSD:g} m, {valid.mean():.1%} valid")
    if color == "match":
        rgb = match_colors(rgb, valid, mean, std)
    classes = predict_large(model, rgb, mean, std, device)
    classes[~valid] = IGNORE_INDEX

    write_geotiff(out / "classes.tif", classes, grid)
    areas = area_table(classes, GSD * GSD)
    areas.to_csv(out / "areas.csv", index=False)
    save_preview(out / "preview.png", rgb, valid, classes, title or folder.name,
                 " colour-matched" if color == "match" else "")
    return areas


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder", help="folder with GovMap exports (*.png + matching *.pgw)")
    p.add_argument("--run", required=True, help="training run folder holding best.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--color", choices=["none", "match"], default="none",
                   help="match: colour-match the picture to the training data first")
    p.add_argument("--out", help="output folder (default outputs/israel/<folder name>[_color])")
    args = p.parse_args()

    folder, device = Path(args.folder), torch.device(args.device)
    out = Path(args.out) if args.out else (
        REPO / "outputs" / "israel" / (folder.name + ("_color" if args.color == "match" else "")))
    model, mean, std = load_run(Path(args.run), device)
    areas = run_folder(folder, out, model, mean, std, device, args.color)

    land = areas[areas["class"] != "water"]
    imp = land.loc[land.impervious, "pixels"].sum() / land.pixels.sum()
    print(areas.drop(columns="impervious").round({"area_m2": 0, "share": 3}).to_string(index=False))
    print(f"Mapped area {areas.area_m2.sum():,.0f} m2 | impervious fraction (water excluded) {imp:.1%}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
