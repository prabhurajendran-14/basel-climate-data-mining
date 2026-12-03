# Basel climate clustering and video object classification

[![CI](https://github.com/prabhurajendran-14/basel-climate-data-mining/actions/workflows/ci.yml/badge.svg)](https://github.com/prabhurajendran-14/basel-climate-data-mining/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Two data-mining problems from SCC.403 *Data Mining* on Lancaster University's MSc Data Science (December 2023), reworked as a reproducible package:

1. **Unsupervised:** group 1,763 daily weather records from Basel, Switzerland (summer and winter days, 2010–2019, 18 variables) into weather types using k-means, a Gaussian mixture and DBSCAN.
2. **Supervised:** tell a car from a motorbike in a police-chase video using only the width, length and area of each object's bounding box (188 detections).

## Results

### Climate clustering

Preprocessing keeps the eight daily means and single-value measures and drops the min/max columns, which correlate strongly with the means. The data is then standardised and projected onto two principal components, which explain 58% of the variance (38% and 19%).

<p align="center"><img src="results/figures/clusters.png" width="900" alt="k-means, GMM and DBSCAN clusters on the first two principal components"></p>

| Method | Chosen by | Clusters | Silhouette ↑ | Davies–Bouldin ↓ |
| --- | --- | --- | --- | --- |
| k-means | silhouette over k = 2…9 | 3 | 0.451 | 0.80 |
| Gaussian mixture | Davies–Bouldin over k = 2…9 | 4 | 0.441 | 0.81 |
| DBSCAN | best silhouette over the k-distance range, ≤ 25% noise | 2 + noise | 0.483* | 0.42* |

\*DBSCAN's scores look best, but they describe one cluster holding 1,678 of the 1,763 days, plus a tiny group of 18 and 67 noise points. The data has no density gaps, so DBSCAN can't separate weather types. That is a finding in itself, not a failure of tuning.

The k-means clusters correspond to recognisable kinds of day:

| Cluster | Days | Mean temp (°C) | Humidity (%) | Sunshine (min) | Rain (mm) | Wind (km/h) | Reads as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 746 | 20.8 | 63 | 644 | 0.5 | 6.1 | warm, sunny summer days |
| 1 | 409 | 8.0 | 77 | 133 | 4.4 | 15.1 | wet, windy, stormy days |
| 2 | 608 | 6.0 | 77 | 279 | 0.8 | 6.8 | calm, grey winter days |

The Gaussian mixture splits the same structure into four, separating out a small group of very windy days (147 days, mean wind 20 km/h).

### Object classification

Accuracy is measured with repeated stratified 5-fold cross-validation (10 repeats, 50 folds). Scaling and PCA are fitted inside each training fold.

| Model | Accuracy (mean ± sd) |
| --- | --- |
| SVM (RBF), 1 PCA component | 0.995 ± 0.011 |
| SVM (RBF), all features | 0.995 ± 0.011 |
| Logistic regression, 1 PCA component | 0.995 ± 0.011 |
| Random forest, all features | 0.995 ± 0.011 |
| **Logistic regression on area alone** | **0.995 ± 0.011** |

The classes are almost perfectly separated by box size, and a one-variable logistic regression on area does as well as anything else. Every model makes the same single mistake per repeat.

## Changes since the 2023 coursework

- **The plotted clusters didn't match the chosen ones.** The original loop scored k = 2…9 and reported k = 3 as best for k-means, but then plotted the labels from the last iteration (k = 9). The GMM plot had the same problem. Each method is now refitted with its chosen setting before plotting and scoring.
- **Simpler, standard scaling.** The original also applied row-wise L2 normalisation after standardising. This projects every day onto a unit sphere, which distorts distances for clustering. It has been dropped.
- **DBSCAN is tuned and judged honestly.** `eps` is now chosen automatically, and cluster sizes are reported next to the scores.
- **More reliable classification estimates.** The original used a single 80/20 split, with only 38 test rows, and scaled the data before splitting. Now scaling sits inside cross-validated pipelines, and an area-only baseline shows how easy the task is.
- **Structure.** The code is now importable functions with tests and CI, and one command regenerates every table and figure.

## Run it

```bash
uv sync --group dev
uv run pytest                                  # tests use synthetic data
uv run python -m datamining.report data/       # needs the three CSVs in data/
```

## Data

The data files aren't committed, so you need to supply them yourself:

- **`ClimateDataBasel.csv`** is a subset of [meteoblue](https://www.meteoblue.com/) historical weather data, supplied with the module.
- **`WLA.csv` and `Labels.csv`** are bounding-box features extracted from the module's video.

Put the three files in `data/`. The tests use synthetic data, so CI doesn't need them.
