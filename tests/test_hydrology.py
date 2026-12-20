"""Hydrology formulas checked against hand-worked numbers."""
import pytest

from src.hydrology import catchment_summary, peak_flow_m3s, runoff_volume_m3, weighted_c

COEFFS = {"roof": (0.9, 0.8, 1.0), "green & soil": (0.3, 0.2, 0.4)}
STORM = {"depth_mm": 30, "intensity_mm_per_h": 36}


def test_volume_claude_md_example():
    # 1,000 m2 of roof, 30 mm of rain, C = 0.9 -> 27 m3
    assert runoff_volume_m3(0.9, 30, 1000) == pytest.approx(27.0)


def test_rational_method():
    # C 0.5, i 36 mm/h = 1e-5 m/s, A 100,000 m2 -> 0.5 * 1e-5 * 1e5 = 0.5 m3/s
    assert peak_flow_m3s(0.5, 36, 100_000) == pytest.approx(0.5)


def test_weighted_c_ignores_water_and_uses_ranges():
    c, lo, hi = weighted_c({"roof": 1000, "green & soil": 3000, "water": 5000}, COEFFS)
    assert c == pytest.approx((0.9 * 1000 + 0.3 * 3000) / 4000)   # 0.45, water not counted
    assert lo == pytest.approx((0.8 * 1000 + 0.2 * 3000) / 4000)
    assert hi == pytest.approx((1.0 * 1000 + 0.4 * 3000) / 4000)


def test_catchment_summary():
    row = catchment_summary({"roof": 1000, "green & soil": 3000, "water": 500}, COEFFS, STORM)
    assert row["land_m2"] == pytest.approx(4000)
    assert row["impervious_frac"] == pytest.approx(0.25)
    assert row["V_m3"] == pytest.approx(0.45 * 0.030 * 4000)
    assert row["Q_m3s"] == pytest.approx(0.45 * 36 / 3.6e6 * 4000)
