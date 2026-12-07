# Predicting Dublin Bikes Station Imbalance 30 Minutes Ahead

Empty Dublin Bikes stations leave people without a bike, and full ones leave them nowhere to return it. This project predicts the state of every Dublin Bikes station **30 minutes ahead**, which is roughly the time a rebalancing van needs (15–25 minutes) to get between stations. Operators then have time to act before a station runs empty or fills up.

We compared logistic regression, linear regression, Random Forest, XGBoost and an LSTM on **13.5 million station readings** from all **115 stations** (January 2022 – August 2025). We then turned the best model's output into a bike-count view that an operator could act on.

![Average station utilisation by hour and weekday](images/utilisation_heatmap_weekday_hour.png)

## Key findings

- **The morning commute is concentrated on Tuesday to Thursday.** Average station utilisation drops most sharply at 7–8am mid-week. Monday and Friday mornings dip far less, which is consistent with hybrid working (the heatmap's colour scale runs from 35% to 40%, so the differences are real but modest).
- **York Street West (station 51) is the hardest place to find a bike.** It had zero bikes in just over half of all readings, and the model flagged it as at risk of running empty more often than any other station.
- **Stations roughly 1–2 km from O'Connell Bridge are the emptiest on average.** They hold fewer bikes than both central and outer stations.
- **Simple models with engineered features beat deep learning.** XGBoost had about half the LSTM's error. The LSTM caught only 11% of stations about to run empty and almost none about to fill up. Because readings arrive at irregular intervals (1–60 minutes apart, median 10), sequence models struggle on this data.
- **Logistic regression is the best early-warning model, but noisy.** It caught 96% of stations about to run empty and 97% about to fill up, at the cost of many false alarms.

## Results

All models were trained on data up to 31 August 2024 and tested on the final 365 days (6.78 million readings), with no shuffling, so no future data leaks into training.

**Predicting utilisation (share of docks holding a bike, 0–1)**

| Model | MAE | RMSE |
|---|---|---|
| Linear regression | 0.257 | 0.302 |
| Random Forest | 0.0420 | 0.0757 |
| **XGBoost** | **0.0416** | **0.0744** |
| LSTM | 0.0849 | 0.1176 |

**Detecting critical stations 30 minutes ahead (recall / precision)**

| Model | Nearly empty (under 5% of docks hold a bike) | Nearly full (over 95%) |
|---|---|---|
| **Logistic regression** | **0.96** / 0.56 | **0.97** / 0.37 |
| XGBoost | 0.78 / 0.83 | 0.55 / 0.85 |
| Random Forest | 0.76 / 0.86 | 0.56 / 0.85 |
| LSTM | 0.11 / 0.96 | 0.00 / 0.32 |

Recall matters most here, since a missed empty station is a stranded customer. False alarms cost a wasted van trip.

**Operator view (XGBoost converted to bike counts)**

- Predicted bikes per station were off by **1.22 bikes** on average (RMSE 2.28).
- "2 or fewer bikes" alert: 0.86 recall, 0.90 precision.
- "2 or fewer free docks" alert: 0.71 recall, 0.87 precision.

| When stations are most at risk | Stations most often empty |
|---|---|
| ![Risk events by hour](images/risk_events_by_hour.png) | ![Stations with highest empty rate](images/stations_highest_empty_rate.png) |

## Approach

We followed CRISP-DM:

1. **Data preparation.** Merged the monthly Dublin Bikes CSVs, which use two different schemas, into one GBFS-style table. Removed a test station (507) and readings with impossible capacities.
2. **Target.** For each reading, the utilisation at the first reading at least 30 minutes later. A fixed 30-minute shift doesn't work because readings are irregular.
3. **Features.**
   - Current utilisation and its 30-minute rolling standard deviation
   - Trend: slope of utilisation, and difference from the recent mean
   - Time of day as sine/cosine, and weekday flag
   - Land use around each station from OpenStreetMap (residential, work, retail, park)
   - Distance band from O'Connell Bridge
4. **Modelling.** Binary and multiclass logistic regression, linear regression, Random Forest, XGBoost (200 trees, depth 6) and an LSTM (3-hour context window).
5. **Operator view.** Converted predicted utilisation into predicted bikes and free docks per station, then ranked stations by risk.

The full write-up is in [`docs/project_report.pdf`](docs/project_report.pdf).

## Repository structure

```
├── notebooks/
│   ├── 01_data_preparation.ipynb                  # merge and clean raw CSVs
│   ├── 02_data_understanding.ipynb                # coverage, sampling, data quality
│   ├── 03_feature_engineering_with_trend.ipynb    # features + OpenStreetMap land use
│   ├── add_capacity_to_stations_features_v2.ipynb # station capacity lookup
│   ├── 04_exploratory_analysis.ipynb              # heatmaps, station rankings
│   ├── 05_modelling_logistic_regression.ipynb     # binary + multiclass
│   ├── 05_modelling_rf_XGB_Linear.ipynb           # regression models
│   ├── 05_modelling_lstm.ipynb                    # sequence model
│   ├── 06_XGB_modelling_prediction_export.ipynb   # final XGBoost + export
│   ├── 06_XGB_business_translation.ipynb          # bike-count operator view
│   └── extra/                                     # early exploration
├── data/
│   ├── raw/          # monthly CSVs go here (not committed)
│   └── processed/    # generated Parquet files (not committed)
├── images/           # figures used in this README
├── docs/             # project report
└── requirements.txt
```

## How to run

1. Install dependencies (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
2. Download the monthly Dublin Bikes historical CSVs for January 2022 – August 2025 from the [Dublinbikes dataset on data.gov.ie](https://data.gov.ie/dataset/dublinbikes-api) into `data/raw/`.
3. Run the notebooks in `notebooks/` in numbered order. They expect to be run from inside `notebooks/` and read and write `../data/processed/`.

The first run of `03_feature_engineering_with_trend.ipynb` queries OpenStreetMap once per station, which can take a while. Later runs reuse the saved station features.

**Known issue:** some intermediate file names changed during the project. `04_exploratory_analysis.ipynb` reads `dublin_bikes_features.parquet`, and the `06_` notebooks read `stations_features_v2.parquet`, but the current notebooks write `dublin_bikes_features_v2.parquet` and `stations_features_v3.parquet`. Update those paths before running end to end.

## Limitations

- No weather data, even though weather is known to affect bike use.
- A single time-based train/test split rather than full time-series cross-validation, and limited hyperparameter tuning.
- The prediction horizon is "at least 30 minutes", not exactly 30, because readings are irregular.
- The rebalancing assumptions (van travel times, thresholds) are reasonable estimates. They aren't Dublin Bikes' actual operating rules.

## Team

Built by **Sergio Arroyo Martin, Hardik Singh Turna, Maxime Garlatti and Thierry Beliere** for the Data Analysis and Mining module of the MSc in Computing at Dublin City University (2026). The project was developed on DCU's internal GitLab, and this repository is a public copy.

## Data and licences

- Dublin Bikes historical data: Dublin City Council, via [data.gov.ie](https://data.gov.ie/dataset/dublinbikes-api), licensed under CC BY 4.0.
- Land-use data © OpenStreetMap contributors, available under the Open Database Licence (ODbL).
