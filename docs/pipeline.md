# Pipeline: from an aerial photo to a peak flow

Five diagrams, from the whole project down to one training step. Method only: no GovMap imagery
and no Israel results here (see `docs/data_access.md`). The diagrams render on GitHub, or in VS
Code with a Mermaid preview extension.

## 1. The whole project

```mermaid
flowchart TB
  subgraph T["1 · Teach the model on open data (OpenEarthMap)"]
    direction LR
    a1["OpenEarthMap<br/>aerial tiles, 0.25–0.5 m<br/>8 hand-labelled classes"] --> a2["Merge to 6 classes<br/>roof · road · developed<br/>water · agriculture · green & soil"]
    a2 --> a3["Split per region<br/>train 1,969 · val 334 · test 384"]
    a3 --> a4["Resample to 1 m<br/>= GovMap pixel size"]
    a4 --> a5["Train the U-Net<br/>30 epochs, about 16 min"]
    a5 --> a6[("best.pt<br/>7.8 M weights")]
  end
  subgraph P["2 · Predict the city (GovMap exports, local only)"]
    direction LR
    b1["Hand exports<br/>PNG + PGW, 1:4000<br/>per area and year"] --> b2["Check and mask<br/>broken tiles, footer,<br/>date box, logo"]
    b2 --> b3["Sliding-window prediction<br/>on a 1 m ITM grid"]
    b3 --> b4["One city map per year<br/>each metre counted once"]
  end
  subgraph M["3 · Measure (hydrology)"]
    direction LR
    c1["Area per class<br/>1 pixel = 1 m²"] --> c2["Impervious share<br/>roof + road + developed"]
    c1 --> c3["C = Σ A·C ÷ A"]
    c3 --> c4["V = C·P·A<br/>Q = C·i·A"]
  end
  subgraph K["4 · Check the result"]
    direction LR
    d1["Built-by-2003 areas<br/>= photo noise"]
    d2["New neighbourhoods<br/>= urbanization signal"]
    d3["OSM building footprints<br/>= roof truth"]
  end
  T -->|"best.pt, the trained weights"| P
  P -->|"one class map per year"| M
  M -->|"C, V, Q per year and area"| K
```

## 2. Teaching the model: one training step, repeated

```mermaid
flowchart LR
  t1["1 m tile<br/>+ its label"] --> t2["Random crop<br/>256 × 256 px"]
  t2 --> t3["Augment<br/>flips, 90° turns,<br/>blur + noise on half"]
  t3 --> t4["Normalise<br/>train mean / std"]
  t4 --> t5["U-Net<br/>forward pass"]
  t5 --> t6["6 scores<br/>per pixel"]
  t6 --> t7["Loss = cross-entropy + Dice<br/>compared with the label"]
  t7 --> t8["Backpropagation<br/>gradient for each weight"]
  t8 --> t9["AdamW step<br/>lr 1e-3, cosine to 0"]
  t9 -->|"next batch of 16"| t5
  t9 -.->|"every 5 epochs"| v1["Validation<br/>mIoU, impervious error"]
  v1 -.->|"best so far"| v2[("save best.pt")]
```

One epoch = one random crop from each of the 1,969 training tiles = 123 batches of 16.
30 epochs = 3,690 weight updates. Validation tiles are never trained on; the test split stays
closed.

## 3. The U-Net (hand-written, `src/model.py`)

```mermaid
flowchart LR
  i0["Photo<br/>3 × 512²"] --> e1["2 conv<br/>32 × 512²"]
  e1 --> e2["pool + 2 conv<br/>64 × 256²"]
  e2 --> e3["pool + 2 conv<br/>128 × 128²"]
  e3 --> e4["pool + 2 conv<br/>256 × 64²"]
  e4 --> bn["Bottleneck<br/>512 × 32²"]
  bn --> u4["up + 2 conv<br/>256 × 64²"]
  u4 --> u3["up + 2 conv<br/>128 × 128²"]
  u3 --> u2["up + 2 conv<br/>64 × 256²"]
  u2 --> u1["up + 2 conv<br/>32 × 512²"]
  u1 --> hd["1×1 conv<br/>6 × 512²"]
  e4 -.->|"skip"| u4
  e3 -.->|"skip"| u3
  e2 -.->|"skip"| u2
  e1 -.->|"skip"| u1
```

The encoder shrinks the picture and learns *what* is there; the decoder grows it back and
the skip connections bring back *where* exactly (thin roads, roof edges). "2 conv" = two
3×3 convolutions, each with batch normalisation and ReLU.

## 4. From one picture to a peak flow (`src/infer.py`, `src/hydrology.py`)

```mermaid
flowchart TB
  p1["govmap.png + govmap.pgw"] --> p2["World file: where each pixel sits<br/>Israeli TM grid, EPSG:2039"]
  p2 --> p3["Mask what is not photo<br/>footer, date box, logo,<br/>black / yellow broken tiles"]
  p3 --> p4["Resample onto a 1 m grid<br/>snapped to whole metres"]
  p4 --> p5["Cut 512 px windows<br/>64 px overlap"]
  p5 --> p6["U-Net: probability of each class<br/>for every pixel"]
  p6 --> p7["Overlaps: probabilities averaged<br/>so window edges leave no seams"]
  p7 --> p8["Highest probability wins<br/>one class per pixel"]
  p8 --> p9[("classes.tif for QGIS<br/>areas.csv in m²")]
  p9 --> h1["Land area A = all pixels but water"]
  p9 --> h2["Impervious share =<br/>roof + road + developed, over A"]
  h1 --> h3["C = Σ A_class · C_class ÷ A"]
  h3 --> h4["V = C · P · A<br/>rain depth P in m"]
  h3 --> h5["Q = C · i · A<br/>i in m/s, A in m²"]
```

## 5. How the model was chosen (validation mIoU, OpenEarthMap, seed 42)

```mermaid
flowchart LR
  s1["Random Forest<br/>baseline<br/>0.287"] --> s2["U-Net v1<br/>cross-entropy<br/>0.430"]
  s2 --> s3["Loss ablation<br/>CE + Dice 0.444<br/>chosen"]
  s3 --> s4["Train at 1 m<br/>0.524"]
  s4 --> s5["Colour jitter<br/>0.504<br/>no gain on old photos"]
  s4 --> s6["Blur + noise<br/>0.518<br/>old photos read well"]
  s6 --> s7["Run A: 80 epochs<br/>0.587<br/>false water in the city"]
  s6 --> s8["Run B: + brightness<br/>0.589<br/>false water, more swing"]
  s6 ==> s9["Israel model<br/>unet_1m_blur, 30 epochs"]
  classDef pick fill:#00a86b,color:#ffffff,stroke:#00a86b
  classDef drop stroke-dasharray:4 3
  class s9 pick
  class s5,s7,s8 drop
```

A higher validation score did not always mean a better map of the target city: runs A and B
won on OpenEarthMap but mistook blue-tinted roofs and dark hillside for water in Modi'in.
Because Modi'in imagery helped choose the model, Modi'in is a development city, not an
independent test (see the README).

## Where each step lives

| Step | Code | Output |
|---|---|---|
| Class merge, crops, augmentation | `src/data.py` | — |
| U-Net | `src/model.py` | — |
| Loss (CE + Dice) | `src/losses.py` | — |
| Training, validation, logging | `src/train.py`, `src/evaluate.py` | `outputs/runs/<time>_<name>/` |
| Prediction on GovMap exports | `src/infer.py` | `classes.tif`, `areas.csv`, `preview.png` |
| Export check | `scripts/check_exports.py` | list of exports to redo |
| City map per year, overlaps once | `scripts/city_map.py` | `outputs/israel/city/` (local) |
| C, V, Q | `src/hydrology.py`, `configs/runoff_coefficients.yaml` | `summary.csv` (local) |
| Noise vs urbanization | `scripts/location_series.py` | `locations_same_ground.csv` (local) |
| Roofs vs OSM | `scripts/osm_roof_check.py` | `osm_check/` (local) |
| Flips on stable ground | `scripts/stable_look.py` | `stable_look/` (local) |
