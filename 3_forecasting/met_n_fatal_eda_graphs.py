from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# Ensure repo root is on sys.path so `util_functions` can be imported
# This uses the script's location to compute the repo root path
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

#functions to enrich the dataset with calendar features 
#(day of week, bank holidays, half term) and covid features (lockdown periods)
import util_functions.data_loading as data_utils
import util_functions.calendar_features as cal_utils
import util_functions.covid_features as covid_utils
import util_functions.weather_features as weather_utils

# functions for plotting/eda
import util_functions.plotting_functions as plot_utils
import util_functions.eda_utils as eda_utils
import util_functions.geo_utils as geo_utils


# ------------------------------
# Parameters and paths
# ------------------------------
# Define data directories
DATA_RAW_DIR = Path('../0_data_raw/accidents')
DATA_CLEAN_DIR = Path('../1_data_clean')
# Define file paths
path_collisions = DATA_RAW_DIR / 'collisions.csv'

GRAPH_ROOT = Path('../4_graphs/n_fatal_met')
EDA_DIR = GRAPH_ROOT / 'eda'

# Crear todas las carpetas
plot_utils.ensure_dir(EDA_DIR)

# ------------------------------
# Data Loading and Preprocessing
# ------------------------------
# loading the daily collisions data
london_districts = [f"E090000{i:02d}" for i in range(1, 34)]

met_daily = data_utils.load_daily_collisions_by_districts(
    path_collisions,
    district_col='local_authority_ons_district',
    districts=london_districts
)

met_daily = met_daily.set_index('date')

# Ensure the index is a complete daily date range, filling missing dates with 0 collisions
met_daily = met_daily.asfreq('D', fill_value=0)


# Enrich with calendar features (day of week, bank holidays, half term)
met_daily = cal_utils.enrich_calendar_features(met_daily)
# Enrich with COVID features (lockdown periods)
met_daily = covid_utils.enrich_covid_features(met_daily)


collisions=pd.read_csv(path_collisions, parse_dates=['date'])
collisions = geo_utils.add_clean_coordinates(collisions)

collisions_met = collisions[
    collisions['local_authority_ons_district'].isin(london_districts)
].copy()


# We need to filter out rows with invalid coordinates before converting to GeoDataFrame
collisions_met = collisions_met[
    collisions_met['new_longitude'].apply(np.isfinite) &
    collisions_met['new_latitude'].apply(np.isfinite)
].copy()
                       
# Enrich with weather-based collision features
met_daily = weather_utils.enrich_weather_features(
    met_daily,
    collisions_met,
    severity_filter=1 # for fatal collisions only
)

# ------------------------------
# Initial Plots
# ------------------------------
# Distribution of daily fatal collisions counts
eda_utils.plot_distribution(met_daily, 
                'n_fatal',
                save_path=EDA_DIR / 'distribution.png')

# Distribution of daily fatal collision counts (Boxplot)
eda_utils.plot_boxplot(met_daily, 
                'n_fatal', 
                save_path=EDA_DIR / 'boxplot.png')

# Line plot of daily fatality counts over time
eda_utils.plot_time_series(met_daily, 
                            'n_fatal', 
                            save_path=EDA_DIR / 'time_series.png')

# Rolling average of daily  fatality counts (365-day window)
eda_utils.plot_rolling_average(met_daily, 'n_fatal', window=365, save_path=EDA_DIR / 'rolling_average.png')

# Rolling average of daily fatality counts by day of week
eda_utils.plot_rolling_by_group(met_daily, 'n_fatal', 'dow_txt', window=52, save_path=EDA_DIR / 'rolling_by_group.png')

# Average daily fatality counts by day of week
eda_utils.plot_grouped_bar(met_daily, 'n_fatal', 'dow_txt', save_path=EDA_DIR / 'grouped_bar_dow.png')

# average daily fatality counts by month
eda_utils.plot_grouped_bar(met_daily, 'n_fatal', 'month', save_path=EDA_DIR / 'grouped_bar_month.png')

# Heatmap of average fatality counts by day of week and weather category
eda_utils.plot_weather_calendar_heatmap_severity(met_daily,
                                            metric_prefix='n_fatal_', 
                                            save_path=EDA_DIR / 'weather_calendar_heatmap.png')

# Heatmap of average fatality counts by month and weather category
eda_utils.plot_weather_seasonal_heatmap_severity(met_daily, 
                            metric_prefix='n_fatal_', 
                            save_path=EDA_DIR / 'weather_seasonal_heatmap.png')

# Stacked bar plot of average fatality counts by month and weather category
eda_utils.plot_weather_monthly_stacked_severity(met_daily,
                            metric_prefix='n_fatal_',
                            save_path=EDA_DIR / 'weather_monthly_stacked.png')



# ------------------------------
# Initial Plots (log)
# ------------------------------
# Create a log-transformed target variable to stabilize variance 
met_daily['n_fatal_log'] = np.log(met_daily['n_fatal'] + 1)


# Distribution of daily fatality counts
eda_utils.plot_distribution(met_daily, 
                'n_fatal_log',
                save_path=EDA_DIR / 'distribution_log.png')

# Distribution of daily collision counts (Boxplot)
eda_utils.plot_boxplot(met_daily, 
                'n_fatal_log', 
                save_path=EDA_DIR / 'boxplot_log.png')

# Line plot of daily fatality counts over time
eda_utils.plot_time_series(met_daily, 
                            'n_fatal_log', 
                            save_path=EDA_DIR / 'time_series_log.png')

# Rolling average of daily  fatality counts (365-day window)
eda_utils.plot_rolling_average(met_daily, 'n_fatal_log', window=365, save_path=EDA_DIR / 'rolling_average_log.png')

# Rolling average of daily fatality counts by day of week
eda_utils.plot_rolling_by_group(met_daily, 'n_fatal_log', 'dow_txt', window=52, save_path=EDA_DIR / 'rolling_by_group_log.png')

# Average daily fatality counts by day of week
eda_utils.plot_grouped_bar(met_daily, 'n_fatal_log', 'dow_txt', save_path=EDA_DIR / 'grouped_bar_dow_log.png')

# average daily fatality counts by month
eda_utils.plot_grouped_bar(met_daily, 'n_fatal_log', 'month', save_path=EDA_DIR / 'grouped_bar_month_log.png')
