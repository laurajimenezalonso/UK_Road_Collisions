from pathlib import Path
import sys
from matplotlib.lines import Line2D
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pmdarima as pm


# Ensure repo root is on sys.path so `util_functions` can be imported
# Ensure repo root is on sys.path so `util_functions` can be imported
# This uses the script's location to compute the repo root path
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

#functions to enrich the dataset with calendar features 
#(day of week, bank holidays, half term) and covid features (lockdown periods)
#from scripts.n_collisions.config import LONDON_LADS
import util_functions.data_loading as data_utils
import util_functions.calendar_features as cal_utils
import util_functions.covid_features as covid_utils
import util_functions.weather_features as weather_utils

# functions for plotting/eda
import util_functions.plotting_functions as plot_utils
import util_functions.eda_utils as eda_utils
import util_functions.geo_utils as geo_utils

# function to split the data into train, validation and test sets based on date ranges
import util_functions.splits as split_utils

# functions for SARIMA modeling and evaluation
import util_functions.sarima_utils as sarima_utils

# functions for XGBoost modeling and evaluation
import util_functions.xgb_utils as xgb_utils


# ------------------------------
# Parameters and paths
# ------------------------------
# Define data directories
DATA_RAW_DIR = Path('../0_data_raw/accidents')
DATA_CLEAN_DIR = Path('../1_data_clean')
# Define file paths
path_collisions = DATA_RAW_DIR / 'collisions.csv'

GRAPH_ROOT = Path('../4_graphs/n_collisions_wm')

EDA_DIR = GRAPH_ROOT / 'eda'


# Crear todas las carpetas
plot_utils.ensure_dir(EDA_DIR)

# ------------------------------
# Data Loading and Preprocessing
# ------------------------------
# loading the daily collisions data
wm_districts = [
    'E08000025', 'E08000026', 'E08000027',
    'E08000028', 'E08000029', 'E08000030', 'E08000031'
]


wm_daily = data_utils.load_daily_collisions_by_districts(
    path_collisions,
    district_col='local_authority_ons_district',
    districts=wm_districts
)

wm_daily = wm_daily.set_index('date')

# Ensure the index is a complete daily date range, filling missing dates with 0 collisions
wm_daily = wm_daily.asfreq('D', fill_value=0)


# Enrich with calendar features (day of week, bank holidays, half term)
wm_daily = cal_utils.enrich_calendar_features(wm_daily)
# Enrich with COVID features (lockdown periods)
wm_daily = covid_utils.enrich_covid_features(wm_daily)


collisions=pd.read_csv(path_collisions, parse_dates=['date'])
collisions = geo_utils.add_clean_coordinates(collisions)

collisions_wm = collisions[
    collisions['local_authority_ons_district'].isin(wm_districts)
].copy()


# We need to filter out rows with invalid coordinates before converting to GeoDataFrame
collisions_wm = collisions_wm[
    collisions_wm['new_longitude'].apply(np.isfinite) &
    collisions_wm['new_latitude'].apply(np.isfinite)
].copy()
                       
# Enrich with weather-based collision features
wm_daily = weather_utils.enrich_weather_features(
    wm_daily,
    collisions_wm,
    severity_filter=None
)

# ------------------------------
# Initial Plots
# ------------------------------
# Distribution of daily collision counts
eda_utils.plot_distribution(wm_daily, 
                'n_collisions',
                save_path=EDA_DIR / 'distribution.png')

# Distribution of daily collision counts (Boxplot)
eda_utils.plot_boxplot(wm_daily, 
                'n_collisions', 
                save_path=EDA_DIR / 'boxplot.png')

# Line plot of daily collision counts over time
eda_utils.plot_time_series(wm_daily, 
                            'n_collisions', 
                            save_path=EDA_DIR / 'time_series.png')

# Rolling average of daily  collision counts (365-day window)
eda_utils.plot_rolling_average(wm_daily, 'n_collisions', window=365, save_path=EDA_DIR / 'rolling_average.png')

# Rolling average of daily collision counts by day of week
eda_utils.plot_rolling_by_group(wm_daily, 'n_collisions', 'dow_txt', window=52, save_path=EDA_DIR / 'rolling_by_group.png')

# Average daily collision counts by day of week
eda_utils.plot_grouped_bar(wm_daily, 'n_collisions', 'dow_txt', save_path=EDA_DIR / 'grouped_bar_dow.png')

# average daily collision counts by month
eda_utils.plot_grouped_bar(wm_daily, 'n_collisions', 'month', save_path=EDA_DIR / 'grouped_bar_month.png')

# Heatmap of average collisions by day of week and weather category
eda_utils.plot_weather_calendar_heatmap(wm_daily, 
                              save_path=EDA_DIR / 'weather_calendar_heatmap.png')

# Heatmap of average collisions by month and weather category
eda_utils.plot_weather_seasonal_heatmap(wm_daily, 
                              save_path=EDA_DIR / 'weather_seasonal_heatmap.png')

# Stacked bar plot of average collisions by month and weather category
eda_utils.plot_weather_monthly_stacked(wm_daily,
                            save_path=EDA_DIR / 'weather_monthly_stacked.png')

# ------------------------------
# Geospatial plots - LAD choropleth original (without dissolving London LADs)
# ------------------------------


# Load LAD boundaries
lad = geo_utils.load_lad_boundaries('../0_data_raw/lad_2023/LAD_DEC_2023_UK_BGC.shp')
lad.head()
lad.plot(figsize=(6,8))


# Convert collisions to GeoDataFrame
gdf = geo_utils.collisions_to_gdf(collisions_wm)

# Spatial join
joined_original = geo_utils.assign_collisions_to_lad(
            gdf, 
            lad, 
            predicate='intersects')



# List of West Midlands LADs for later filtering

WEST_MIDLANDS_LADS = [
    'Birmingham','Coventry','Dudley','Sandwell',
    'Solihull','Walsall','Wolverhampton'
]


# Count collisions per LAD
counts_original = geo_utils.count_collisions_by_lad(joined_original)
counts_wm = counts_original[counts_original["LAD23NM"].isin(WEST_MIDLANDS_LADS)]



lad_wm= lad[lad["LAD23NM"].isin(WEST_MIDLANDS_LADS)]


# Plot choropleth
geo_utils.plot_lad_choropleth(lad_wm, 
                              counts_wm, 
                              title='Collisions per Local Authority District (Original)',
                              save_path=EDA_DIR / 'lad_choropleth_original.png')





# ------------------------------
# Graphs of fatal collision clusters in the UK
# ------------------------------

# Plot of fatal collision clusters in the UK
collisions_wm['decade'] = (collisions_wm['date'].dt.year // 10) * 10

# To visualize the spatial distribution of fatal collisions, 
# we can create a sample of the data to avoid overcrowding the plot.
#  We will take a random sample of 10% of the collisions, stratified by decade to ensure we have representation from each time period.
SAMPLE_FRAC = 0.10  # 10% del total

collisions_wm_sample = collisions_wm.sample(
    frac=SAMPLE_FRAC,
    random_state=42
)

print('Full collisions:', collisions_wm.shape)
print('Sample collisions:', collisions_wm_sample.shape)

(
    collisions_wm_sample['decade']
    .value_counts(normalize=True)
    .sort_index()
)


geo_utils.plot_uk_fatal_clusters_lad(
    collisions=collisions_wm_sample,
    lad_gdf=lad_wm,
    zoom_uk=False,
    save_path=EDA_DIR / 'uk_fatal_clusters.png',
    title=f'UK collisions (samples)'
)

# Plot clusters by decade

decades = sorted(collisions_wm_sample['decade'].dropna().unique())

for dec in decades:
    df_decade = collisions_wm_sample[collisions_wm_sample['decade'] == dec]

    print(f'{dec}s -> {df_decade.shape[0]} points')

    geo_utils.plot_uk_fatal_clusters_lad(
        collisions=df_decade,
        lad_gdf=lad_wm,   # tu LAD ya cargado fuera
        lon_col='new_longitude',
        lat_col='new_latitude',
        zoom_uk=False,
        save_path=EDA_DIR / f'uk_fatal_clusters_{int(dec)}s.png',
        title=f'UK collisions ({int(dec)}s)'
    )


collisions_wm['decade'].value_counts().sort_index()


# We filter points with valid coordinates and create a GeoDataFrame for the spatial join

import geopandas as gpd
# Build UK polygon from all LAD geometries
wm_polygon = lad_wm.geometry.unary_union


# Fast bounding box pre-filter (cheap and vectorised)
bbox_mask = (
    (gdf["new_longitude"] >= -8.5) &
    (gdf["new_longitude"] <= 2.5) &
    (gdf["new_latitude"] >= 49.5) &
    (gdf["new_latitude"] <= 60.9)
)

gdf_bbox = gdf[bbox_mask]

# Accurate geometric filter on reduced set
collisions_clean = gdf_bbox[
    gdf_bbox.geometry.within(wm_polygon)
].copy()

# aggregate by decade again after cleaning
collisions_clean['decade'] = (collisions_clean['date'].dt.year // 10) * 10

# create a sample of the cleaned collisions data for plotting
new_collisions_sample = collisions_clean.sample(frac=SAMPLE_FRAC, random_state=42)

# plot clusters by decade with the cleaned data
for dec in sorted(new_collisions_sample['decade'].unique()):
    df_dec = new_collisions_sample[new_collisions_sample["decade"] == dec]

    geo_utils.plot_uk_fatal_clusters_lad(
        collisions=df_dec,
        lad_gdf=lad_wm,   
        lon_col='new_longitude',
        lat_col='new_latitude',
        zoom_uk=False,
        save_path=EDA_DIR / f'uk_fatal_clusters_cleaned_{int(dec)}s.png',
        title=f'UK collisions (cleaned) ({int(dec)}s)'
    )

