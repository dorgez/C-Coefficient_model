"""GovMap footer strip detection on synthetic exports."""
import numpy as np

from src.infer import footer_rows


def export(width: int, text_share: float) -> np.ndarray:
    """A dark 'photo' of 200 rows with a 30-row white footer whose rows 8-18 (from the bottom)
    hold a text line covering `text_share` of the width."""
    rgb = np.full((230, width, 3), 90, np.uint8)
    rgb[200:] = 255
    rgb[230 - 18:230 - 8, : int(width * text_share)] = 0
    return rgb


def test_wide_export():
    assert footer_rows(export(3000, 0.2)) == 30


def test_narrow_export_text_line_is_bridged():
    # 800 px wide: the text line makes its rows mostly dark, the strip is still 30 rows
    assert footer_rows(export(800, 0.7)) == 30


def test_no_footer():
    assert footer_rows(np.full((100, 500, 3), 90, np.uint8)) == 0
