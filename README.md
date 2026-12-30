
# Vegetation Dynamics as a Predictor of Streamflow

AML 2026–2027 · Remote Sensing Project

**Research question:** Does catchment vegetation activity (NDVI) improve streamflow prediction in Spain (CAMELS-ES), and does the gain hold for Swiss catchments (CAMELS-CH)?

**Project plan:** see [docs/plan.md](docs/plan.md) for roles, weekly tasks per person and safety rules.

## Team

| Role | Person | Focus |
|---|---|---|
| A | Léon | Satellite data: MODIS NDVI, Google Earth Engine, quality control |
| B | Jérémy | Modelling: pipeline, baseline, NDVI model, transfer to Switzerland |
| C | Michael | Hydrology & analysis: exploration, lags, snow, Swiss data, interpretation, maps |

## Setup

Requirements: [git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone <repo-url>
cd <repo-name>
uv sync                          # creates .venv with the exact locked versions
uv run earthengine authenticate  # one-time Google Earth Engine login
uv run jupyter notebook          # start Jupyter
```

In VS Code, select `.venv` as the Python interpreter / notebook kernel.

You need a Google Earth Engine account registered for non-commercial use, linked to a Google Cloud project.
In notebooks that use Earth Engine, set `EE_PROJECT` (in the setup cell) to **your own** project ID. If `earthengine authenticate` is blocked by Google ("This app is blocked"), run `ee.Authenticate()` inside the notebook instead and paste the code it gives you.

## Data

Data is **not** stored in git.

| Dataset | Use | Source |
|---|---|---|
| CAMELS-ES | Discharge, ERA5-Land meteorology, catchment attributes (Spain) | [Zenodo](https://zenodo.org/records/8428374) (use latest version) |
| CAMELS-CH (+ Caravan extension CH) | Same for Switzerland, snow, glaciers | [Zenodo](https://zenodo.org/records/15025258) |
| MODIS MOD13Q1 | 16-day NDVI, 250 m | Google Earth Engine |

Extensions if time allows: Sentinel-2, Landsat, CHIRPS, MODIS ET (MOD16A2GF).

## NDVI data (role A, notebooks 04 and 09)

| File | Content |
|---|---|
| `data/processed/ndvi_camels_es_modis.csv` | NDVI for the 269 CAMELS-ES basins: 269 × 480 dates = 129 120 rows (in Git) |
| `data/processed/ndvi_camels_ch_modis.csv` | NDVI for the 296 CAMELS-CH basins: 296 × 480 dates = 142 080 rows (in Git) |
| `results/04_ndvi_fragile_basins_EL.csv` | Spain: the 9 basins the satellite often can't see (snow) |

The NDVI files are already computed: no need to run Earth Engine to use them. To compute one again, delete it and run the « NDVI for the … basins » cell of `notebooks/04_ndvi_all_basins_EL.ipynb` (Spain, about 1 hour) or `notebooks/09_ndvi_swiss_basins_EL.ipynb` (Switzerland); this needs an Earth Engine account. Method and checks: notebooks 03 (6 test basins), 04 (Spain) and 09 (Switzerland).

**How to read it**

- **Source:** MODIS MOD13Q1 v6.1, 250 m, one value every 16 days; pixels flagged as snow or cloud are removed.
- **`date`:** last day of the 16-day period. A value is only known from this date on: never use it before (no temporal leakage).
- **Period:** 2000-03-04 → 2020-12-31.
- **`ndvi`:** mean NDVI of the visible pixels of the basin; empty when no pixel is visible (Spain: 157 rows, 0.12 %; Switzerland: 11 724 rows, 8.3 %).
- **`valid_pixel_fraction`:** part of the basin the satellite really saw (0 to 1). Low in winter in snowy basins, where the NDVI then describes only the snow-free valleys. No threshold applied: how to handle this (threshold, summer only, removing snowy basins) is to be decided in the next steps.
- **Switzerland:** 38 % of the rows have less than half of the basin visible (5 % in Spain), because of the snow. In the Alps, the NDVI is mostly usable from July to October.
- **Nested basins:** many basins lie inside bigger ones (in Spain, only 90 of the 269 are independent). To keep in mind for the train / test split.

## Repository structure

```
├── data/            # local only (gitignored)
│   ├── raw/         # downloaded datasets, GEE exports
│   └── processed/   # cleaned / merged datasets
├── gee/             # Earth Engine extraction scripts
├── src/             # reusable Python code (loading, features, models, metrics)
├── notebooks/       # exploration and analysis
├── results/         # figures and tables (small files, committed)
└── docs/            # data sheets, notes, report material
```

## Key decisions

_To be filled in after the 03.12 meeting._

- **Target:** specific discharge (mm/day)
- **Time step:** _daily / monthly_
- **Catchments kept:** _criteria, e.g. < 20 % missing discharge 2000–2020_
- **Splits (by year, never random):** train 2000–2013 · val 2014–2016 · test 2017–2020
- **Metrics:** NSE, KGE
- **NDVI file format:** `gauge_id, date, ndvi, valid_pixel_fraction`
- EFAS simulated discharge is a **benchmark only**, never a model input.

## Working rules

**Git**

- Your own notebooks and their figures in `results/` can go straight to `main`. Run `git pull --rebase` before you push.
- Changes others depend on (`src/`, `pyproject.toml` / `uv.lock`, data formats) go on a branch with a pull request, so someone else reviews them.
- Don't edit someone else's notebook: ask them, or copy it into your own.
- Pull often and run `uv sync` afterwards.

**Environment**

- Add packages with `uv add <package>` (never `pip install`), then commit `pyproject.toml` and `uv.lock`.

**Notebooks**

- Before committing: _Kernel → Restart & Run All_, so outputs match the code.
- Reusable code goes in `src/`, not copy-pasted between notebooks.
- Save final figures to `results/` as PNG; avoid committing huge interactive maps.

**Data paths**

- Always use relative paths from the repo root (e.g. `data/raw/...`), never personal absolute paths.

## Timeline

| Week | Dates | Milestone |
|---|---|---|
| 1 | 03.12 – 09.12 | Merged dataset + baseline score |
| 2 | 10.12 – 16.12 | NDVI vs baseline comparison for Spain, go/no-go for Switzerland |
| 3 | 17.12 – 23.12 | Transfer to Switzerland, report and presentation |

Detailed tasks per person: [docs/plan.md](docs/plan.md).
