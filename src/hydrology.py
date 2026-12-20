"""Class areas -> weighted runoff coefficient C -> runoff volume V and peak flow Q.

    Weighted C = sum(A_class * C_class) / sum(A_class)       (land classes only; water excluded)
    V [m3]     = C * P [m] * A [m2]                           (volume of one rain event)
    Q [m3/s]   = C * i [m/s] * A [m2]                         (rational method, peak flow)

SI units only. The design storm in the config keeps the IDF-curve units (P in mm, i in mm/h);
they are converted here: 1 mm = 0.001 m, 1 mm/h = 1 / 3.6e6 m/s.

Every number comes as a central value plus a [min, max] range from the per-class C ranges in
configs/runoff_coefficients.yaml (e.g. "developed" = cement OR compacted dirt, so its C is wide).
Run on an area table from src/infer.py:  uv run python -m src.hydrology outputs/israel/<x>/areas.csv
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

from src.data import IMPERVIOUS, REPO

COEFFS_PATH = REPO / "configs" / "runoff_coefficients.yaml"
MM_PER_H_TO_M_PER_S = 1 / 3.6e6


def load_coefficients(path: Path = COEFFS_PATH) -> tuple[dict, dict]:
    """-> ({class: (C, C_min, C_max)} for land classes, design storm dict)."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    coeffs = {name: (v["C"], v["C_min"], v["C_max"])
              for name, v in cfg["classes"].items() if not v.get("excluded")}
    for name, (c, lo, hi) in coeffs.items():
        if c is None or not lo <= c <= hi:
            raise ValueError(f"{name}: need C_min <= C <= C_max, got {lo}, {c}, {hi}")
    return coeffs, cfg["design_storm"]


def weighted_c(areas_m2: dict[str, float], coeffs: dict) -> tuple[float, float, float]:
    """Area-weighted C over the land classes (classes missing from `coeffs` are ignored).
    The min/max use every class at its own min/max: the widest honest range."""
    land = {k: a for k, a in areas_m2.items() if k in coeffs}
    total = sum(land.values())
    return tuple(sum(a * coeffs[k][j] for k, a in land.items()) / total for j in range(3))


def runoff_volume_m3(c: float, depth_mm: float, area_m2: float) -> float:
    return c * depth_mm / 1000.0 * area_m2


def peak_flow_m3s(c: float, intensity_mm_h: float, area_m2: float) -> float:
    return c * intensity_mm_h * MM_PER_H_TO_M_PER_S * area_m2


def catchment_summary(areas_m2: dict[str, float], coeffs: dict, storm: dict) -> dict:
    """One row: land area, impervious fraction, C, V and Q, each with its range."""
    land = {k: a for k, a in areas_m2.items() if k in coeffs}
    a_m2 = sum(land.values())
    c, c_lo, c_hi = weighted_c(land, coeffs)
    row = {"land_m2": a_m2,
           "impervious_frac": sum(a for k, a in land.items() if k in IMPERVIOUS) / a_m2,
           "C": c, "C_min": c_lo, "C_max": c_hi}
    for tag, cc in (("", c), ("_min", c_lo), ("_max", c_hi)):
        row[f"V_m3{tag}"] = runoff_volume_m3(cc, storm["depth_mm"], a_m2)
        row[f"Q_m3s{tag}"] = peak_flow_m3s(cc, storm["intensity_mm_per_h"], a_m2)
    return row


def areas_from_csv(path: Path) -> dict[str, float]:
    """areas.csv written by src/infer.py -> {class: m2}."""
    df = pd.read_csv(path)
    return dict(zip(df["class"], df["area_m2"]))


def main(paths: list[str]) -> None:
    coeffs, storm = load_coefficients()
    rows = [{"areas": p, **catchment_summary(areas_from_csv(Path(p)), coeffs, storm)} for p in paths]
    print(f"Design storm: P = {storm['depth_mm']} mm, i = {storm['intensity_mm_per_h']} mm/h "
          f"({storm['duration_min']} min, {storm['return_period_years']}-year)")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
