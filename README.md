# Forecasting Daily Road Traffic Collisions in the UK

A comparative study of statistical and machine learning models for forecasting daily road traffic collisions across multiple UK regions, using the STATS19 dataset.

## Overview

This project forecasts two daily target variables — total road traffic collisions (`n_collisions`) and fatal collisions (`n_fatal`) — across four regions: the UK aggregate, London, West Midlands and West Yorkshire.

Nine model configurations are compared across two families:

- **Statistical models**: SARIMA (four specifications), Auto ARIMA, and Auto ARIMA with exogenous regressors (calendar, COVID-19 restrictions, weather)
- **Machine learning models**: Decision Tree, Random Forest, XGBoost (default and tuned), and CatBoost

Models are evaluated using MAE, RMSE and MASE, with residual diagnostics (Ljung-Box test) for statistical models, and feature importance / SHAP analysis for ML models.

## Project structure

```

.
├── 0_data_raw/
│   ├── accidents/
│   │   ├── collisions.csv
│   │   ├── casualties.csv
│   │   ├── vehicles.csv
│   │   └── collisions_2025.csv
│   ├── lad_2023/
│   └── ons/
├── 2_exploration/
├── 3_forecasting/
├── 4_graphs/
├── 5_results/
├── 6_html/
├── util_functions/
└── README.md
```

## Data

This project uses **STATS19**, the official UK police-reported road traffic collision dataset published by the Department for Transport (DfT), covering data from 1979 to the present.

Due to its size, the raw STATS19 data is **not included** in this repository. You can download it directly from:

- [data.gov.uk – Road Safety Data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data)
- [DfT STATS19 documentation](https://www.gov.uk/guidance/road-accident-and-safety-statistics-guidance)

The analysis uses the **Collisions** table, aggregated to a daily level by region, from January 2010 onwards.

To reproduce this project:
1. Download the Collisions, Vehicles and Casualties CSV files for the relevant years from the link above.
2. Place them in `0_data_raw/accidents/` (e.g. `collisions.csv`, `vehicles.csv`, `casualties.csv`, and the separately downloaded provisional `collisions_2025.csv`).
3. Supporting geographic and contextual data (Local Authority District boundaries, ONS lookups) go in `0_data_raw/lad_2023/` and `0_data_raw/ons/`.
4. Run the data preparation and exploration notebooks/scripts to generate the daily regional time series.

## Setup

This project uses [Poetry](https://python-poetry.org/) for dependency management.

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
poetry install
poetry shell
```

## Usage

*(Add specific instructions here, e.g.:)*

```bash
# Run data preparation
python src/prepare_data.py

# Train and evaluate models
python src/run_models.py --region uk --target n_collisions
```

Or open the notebooks in `notebooks/` to follow the full analysis step by step.

## Methodology

The project follows the **CRISP-DM** framework:

1. **Business & Data Understanding** – defining the forecasting problem and exploring the STATS19 dataset
2. **Data Preparation** – daily aggregation, calendar features, COVID-19 restriction periods, weather-based features, lagged variables
3. **Modelling** – nine model configurations trained on a 2010–2023 training set
4. **Evaluation** – validation on 2024 data, blind test on provisional 2025 data

## Key findings

- Boosting models (XGBoost, CatBoost) outperform SARIMA at UK and London level, but SARIMA is competitive or better in smaller regions (West Midlands, West Yorkshire).
- The relative advantage of ML over SARIMA shrinks as series size decreases.
- Adding exogenous regressors (COVID-19, calendar, weather) lowers AIC but rarely improves out-of-sample accuracy.
- Forecasting fatal collisions (`n_fatal`) is substantially harder than total collisions across all regions and models.

## Author

Laura Jiménez Alonso — June 2026

## License

This project is licensed under the [MIT License](LICENSE).

If you use this work in your research, please consider citing it:

> Jiménez Alonso, L. (2026). *Forecasting Daily Road Traffic Collisions in the UK: A Comparative Study of Statistical and Machine Learning Models Across Multiple Regions Using STATS19 Data*.

