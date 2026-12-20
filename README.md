# C-Coefficient Model

**How much did twenty years of building raise the flood flow in Modi'in?** In the new
neighbourhoods, the design peak flow rose by 34–46%.
**[Read the full story on my blog →](https://dorgez.github.io/posts/modiin-unet/)**

[![Modi'in in 2003 and 2026: aerial photos and the model's land-cover maps](reports/figures/modiin_2003_vs_2026.png)](https://dorgez.github.io/posts/modiin-unet/)

*Modi'in in 2003 and 2026 on the ground mapped in every year: aerial photos (top) and the land-cover
classes predicted by the model (bottom). Imagery: GovMap, Survey of Israel.*

Segment aerial images of cities into 6 land-cover classes with a U-Net written in PyTorch, then turn the map into impervious fraction, runoff coefficient C, runoff volume and peak flow Q (rational method) for urban catchments in Israel.

**Status:** work in progress. See [docs/progress.md](docs/progress.md).

## How Israel imagery was used (read before any Israel result)

- No Israeli pixel or label was used to train any model. Training uses only OpenEarthMap
  (75 regions, none in Israel).
- Israel imagery (Modi'in, GovMap orthophoto) did shape three choices:
  - the strength of the blur augmentation was calibrated to the measured sharpness of the 2003
    orthophoto (an image statistic, no labels);
  - blur augmentation was kept over colour jitter after a roof check on a stable Modi'in
    neighbourhood (old photo against new photo);
  - the 30-epoch `unet_1m_blur` was kept over an 80-epoch model with a better validation score,
    because the 80-epoch model mapped far more water in Modi'in than the city has. The Modi'in
    maps use its three training seeds, averaged per pixel.
- So Modi'in is a development city, not an unseen test city. Its results show how the model
  behaves on Israeli imagery, but they are not an independent measure of accuracy and are
  likely somewhat optimistic. No separate Israeli test city is planned.

## Results so far (Modi'in, 2003 to 2026)

- **Model:** a U-Net written by hand in PyTorch (7.8 M weights), trained only on OpenEarthMap at
  1 m. On validation tiles from the training regions it reaches mIoU 0.525 and an impervious-share
  error of 5.2 percentage points, against 0.287 and 14.7 for a pixel-wise Random Forest.
- **New neighbourhoods:** in five areas built after 2003 (4.15 km² of ground), the impervious
  share rose from 1–15% to 36–48%, and the 5-year design peak flow Q rose by 34–46%. The same
  storm is used in every year, so the rise comes from C alone.
- **Photo noise:** in seventeen areas already built by 2003, Q swings by about 12.5% between
  single photo years, because the photos differ. The city-wide rise (+10.9% in Q over the
  17.27 km² mapped in every year) is not larger than this noise.
- **Roofs against OpenStreetMap (2026):** 2.44 km² predicted against 2.28 km² of footprints; 83%
  of the footprint area is found as roof within 2 m.
- Every Modi'in number is printed by `uv run python scripts/article_numbers.py`, from the local
  results in `outputs/israel/city_ens3`.

## Data and credit

- **Orthophotos of Modi'in. Imagery: GovMap, Survey of Israel.** GovMap allowed their use for
  this project on 2026-12-09, with credit. They were exported by hand and are not in this
  repository.
- **Training data:** OpenEarthMap (Xia et al., WACV 2023), Zenodo record 7223446, under the
  licence of each source region. No OpenEarthMap imagery or labels are in this repository.
- **Building footprints:** © OpenStreetMap contributors, ODbL.

## Setup

```bash
pip install uv
uv sync                               # Python 3.12 + PyTorch (CUDA 12.6 build)
uv run python scripts/check_env.py    # checks the GPU
```
