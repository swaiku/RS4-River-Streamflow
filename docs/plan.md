# Project plan: vegetation and streamflow (3 people)

**Research question:** Does NDVI improve streamflow prediction in Spain (CAMELS-ES), and does the gain hold for Swiss catchments (CAMELS-CH)?

**Dates:** 03.12 – 23.12.2026 (to be adjusted to the actual deadline).

## Roles

| Role | Person | Focus |
|---|---|---|
| A | Léon | Satellite data: MODIS NDVI, Google Earth Engine, quality control |
| B | Jérémy | Modelling: pipeline, baseline, model with NDVI, transfer to Switzerland |
| C | Michael | Hydrology and analysis: exploration, lags, snow, Swiss data, interpretation, maps |

## To agree on together (03.12)

- **NDVI file format:** `gauge_id, date, ndvi, valid_pixel_fraction`
- **Catchments, splits, time step, horizon:** list of catchments kept; split periods (e.g. train 2000–2013, val 2014–2016, test 2017–2020); time step; prediction horizon
- **Target and inputs:** specific discharge (mm/day) as target; ERA5-Land meteorology for both Spain and Switzerland
- **Organisation:** shared Git repository; meetings twice a week

## Week 1 (03.12 – 09.12): foundations

**Milestone:** merged dataset and baseline score.

| Role | Tasks | Deliverable |
|---|---|---|
| A | Extract MODIS MOD13Q1 NDVI per catchment and date, with cloud mask. Validate on 5–10 catchments, then run all 269. | Spain NDVI file and quality report (share of valid data) |
| B | Data pipeline, temporal splits, NSE and KGE metrics. Meteo-only baseline (LightGBM) with rolling means and sums. | Baseline score for Spain |
| C | Explore CAMELS-ES (missing values, seasonality, catchment map), using the latest version. Get CAMELS-CH and check its contents (catchments, period, variables). Add snow (ERA5-Land snow water equivalent) to the features. | Data sheet for Spain and Switzerland |

## Week 2 (10.12 – 16.12): A/B comparison on Spain

**Milestone:** Spain A/B comparison done. Go/no-go decision for the Swiss phase.

| Role | Tasks |
|---|---|
| A | Build NDVI features: lags, seasonal anomalies, rolling means. Extract NDVI and snow for the Swiss catchments, same procedure as Spain. |
| B | Model with NDVI vs baseline, same splits. Simple tuning; LSTM only if time allows. |
| C | Analyse NDVI/streamflow lags after removing seasonality. Harmonise static attributes and ERA5-Land meteorology for Switzerland. Classify Swiss catchments: Plateau, Prealps, Alps, glacierised, regulated. |

## Week 3 (17.12 – 23.12): transfer and submission

**Milestone:** report and presentation reviewed by everyone.

| Role | Tasks | Writing |
|---|---|---|
| A | Maps of the gain per catchment, final figures. | Data section |
| B | Transfer: (1) zero-shot Spain → Switzerland, (2) small fine-tuning, (3) Switzerland-only training. A vs B each time. | Method and modelling results |
| C | Swiss results by catchment type; interpretation (snow, forest, regulation). | Discussion and limitations |

## Safety rules

- If the Spain A/B comparison isn't stable by the end of week 2, the Swiss test becomes a limited exploratory analysis of the Plateau only.
- Sentinel-2, Landsat and embeddings only if everything else is finished.
- No temporal leakage: split by years, never randomly.
- EFAS simulated discharge is a benchmark, never an input.
- Everyone reviews someone else's code, so each person can explain the whole project.
