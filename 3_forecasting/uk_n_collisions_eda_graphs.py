from pathlib import Path
import sys
from matplotlib.lines import Line2D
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

GRAPH_ROOT = Path('../4_graphs/n_collisions_uk')
EDA_DIR = GRAPH_ROOT / 'eda'

# Crear todas las carpetas
plot_utils.ensure_dir(EDA_DIR)

ZONE='UK'

# ------------------------------
# Data Loading and Preprocessing
# ------------------------------
# loading the daily collisions data
uk_daily = data_utils.load_daily_collisions(path_collisions)

uk_daily = uk_daily.set_index('date')

# Ensure the index is a complete daily date range, filling missing dates with 0 collisions
uk_daily = uk_daily.asfreq('D', fill_value=0)

# Enrich with calendar features (day of week, bank holidays, half term)
uk_daily = cal_utils.enrich_calendar_features(uk_daily)
# Enrich with COVID features (lockdown periods)
uk_daily = covid_utils.enrich_covid_features(uk_daily)


collisions=pd.read_csv(path_collisions, parse_dates=['date'])
collisions = geo_utils.add_clean_coordinates(collisions)

# We need to filter out rows with invalid coordinates before converting to GeoDataFrame
collisions = collisions[
    collisions['new_longitude'].apply(np.isfinite) &
    collisions['new_latitude'].apply(np.isfinite)
].copy()
                       
# Enrich with weather-based collision features
uk_daily = weather_utils.enrich_weather_features(
    uk_daily,
    collisions,
    severity_filter=None # for all collisions
)



# ------------------------------
# Initial Plots
# ------------------------------
# Distribution of daily collision counts
eda_utils.plot_distribution(uk_daily, 
                'n_collisions',
                save_path=EDA_DIR / 'distribution.png',
                zone=ZONE)

# Distribution of daily collision counts (Boxplot)
eda_utils.plot_boxplot(uk_daily, 
                'n_collisions', 
                save_path=EDA_DIR / 'boxplot.png', zone=ZONE)

# Line plot of daily collision counts over time
eda_utils.plot_time_series(uk_daily, 
                            'n_collisions', 
                            save_path=EDA_DIR / 'time_series.png', zone=ZONE)

# Rolling average of daily  collision counts (90-day window)
eda_utils.plot_rolling_average(uk_daily, 'n_collisions', window=90, save_path=EDA_DIR / 'rolling_average.png', zone=ZONE)

# Rolling average of daily collision counts by day of week
eda_utils.plot_rolling_by_group(uk_daily, 'n_collisions', 'dow_txt', window=52, save_path=EDA_DIR / 'rolling_by_group.png', zone=ZONE)

# Average daily collision counts by day of week
eda_utils.plot_grouped_bar(uk_daily, 'n_collisions', 'dow_txt', save_path=EDA_DIR / 'grouped_bar_dow.png', zone=ZONE)

# average daily collision counts by month
eda_utils.plot_grouped_bar(uk_daily, 'n_collisions', 'month', save_path=EDA_DIR / 'grouped_bar_month.png', zone=ZONE)


# Heatmap of average collisions by day of week and weather category
eda_utils.plot_weather_calendar_heatmap(uk_daily, 
                              save_path=EDA_DIR / 'weather_calendar_heatmap.png', zone=ZONE)

# Heatmap of average collisions by day of week and weather category
eda_utils.plot_weather_calendar_heatmap_percentage(uk_daily, 
                              save_path=EDA_DIR / 'weather_calendar_heatmap.png', zone=ZONE)

# Heatmap of average collisions by month and weather category
eda_utils.plot_weather_seasonal_heatmap(uk_daily, 
                              save_path=EDA_DIR / 'weather_seasonal_heatmap.png', zone=ZONE)

# Heatmap of average collisions by month and weather category
eda_utils.plot_weather_seasonal_heatmap_percentage(uk_daily, 
                              save_path=EDA_DIR / 'weather_seasonal_heatmap_percentage.png', zone=ZONE)

# Stacked bar plot of average collisions by month and weather category
eda_utils.plot_weather_monthly_stacked(uk_daily,
                            save_path=EDA_DIR / 'weather_monthly_stacked.png', zone=ZONE)

eda_utils.plot_seasonal_decomposition(uk_daily, 'n_collisions', save_path=EDA_DIR / 'seasonal_decomposition.png', zone=ZONE)


eda_utils.plot_acf_series(uk_daily, 'n_collisions', save_path=EDA_DIR / 'acf_pacf.png', zone=ZONE)

eda_utils.plot_stl_decomposition(uk_daily, 'n_collisions', save_path=EDA_DIR / 'stl_decomposition.png', zone=ZONE) 




# ------------------------------
# Initial Plots from 2010
# ------------------------------

daily_modern = uk_daily.loc['2010-01-01':].copy()
# Distribution of daily collision counts from 2010
eda_utils.plot_distribution(daily_modern, 
                'n_collisions',
                save_path=EDA_DIR / 'distribution_modern.png',
                zone=ZONE)

# Distribution of daily collision counts (Boxplot) from 2010
eda_utils.plot_boxplot(daily_modern, 
                'n_collisions', 
                save_path=EDA_DIR / 'boxplot_modern.png', zone=ZONE)

# Line plot of daily collision counts over time from 2010
eda_utils.plot_time_series(daily_modern, 
                            'n_collisions', 
                            save_path=EDA_DIR / 'time_series_modern.png', zone=ZONE)

# Rolling average of daily  collision counts (90-day window) from 2010
eda_utils.plot_rolling_average(daily_modern, 'n_collisions', window=90, save_path=EDA_DIR / 'rolling_average_modern.png', zone=ZONE)

# Rolling average of daily collision counts by day of week from 2010
eda_utils.plot_rolling_by_group(daily_modern, 'n_collisions', 'dow_txt', window=52, save_path=EDA_DIR / 'rolling_by_group_modern.png', zone=ZONE)

# Average daily collision counts by day of week from 2010
eda_utils.plot_grouped_bar(daily_modern, 'n_collisions', 'dow_txt', save_path=EDA_DIR / 'grouped_bar_dow_modern.png', zone=ZONE)

# average daily collision counts by month from 2010
eda_utils.plot_grouped_bar(daily_modern, 'n_collisions', 'month', save_path=EDA_DIR / 'grouped_bar_month_modern.png', zone=ZONE)


# Heatmap of average collisions by day of week and weather category from 2010
eda_utils.plot_weather_calendar_heatmap(daily_modern, 
                              save_path=EDA_DIR / 'weather_calendar_heatmap_modern.png', zone=ZONE)

# Heatmap of average collisions by day of week and weather category from 2010
eda_utils.plot_weather_calendar_heatmap_percentage(daily_modern, 
                              save_path=EDA_DIR / 'weather_calendar_heatmap_percentage_modern.png', zone=ZONE)

# Heatmap of average collisions by month and weather category from 2010
eda_utils.plot_weather_seasonal_heatmap(daily_modern, 
                              save_path=EDA_DIR / 'weather_seasonal_heatmap_modern.png', zone=ZONE)

# Heatmap of average collisions by month and weather category from 2010
eda_utils.plot_weather_seasonal_heatmap_percentage(daily_modern, 
                              save_path=EDA_DIR / 'weather_seasonal_heatmap_percentage_modern.png', zone=ZONE)

# Stacked bar plot of average collisions by month and weather category from 2010
eda_utils.plot_weather_monthly_stacked(daily_modern,
                            save_path=EDA_DIR / 'weather_monthly_stacked_modern.png', zone=ZONE)

eda_utils.plot_seasonal_decomposition(daily_modern, 'n_collisions', save_path=EDA_DIR / 'seasonal_decomposition_modern.png', zone=ZONE)


eda_utils.plot_acf_series(daily_modern, 'n_collisions', save_path=EDA_DIR / 'acf_pacf_modern.png', zone=ZONE)



eda_utils.plot_stl_decomposition(daily_modern, 'n_collisions', save_path=EDA_DIR / 'stl_decomposition_modern.png', zone=ZONE) 


# ------------------------------
# Boxplots of daily collision counts for pre-covid, lockdown and post-lockdown periods
# ------------------------------

daily_modern_pre_covid = uk_daily.loc['2010-01-01':'2019-12-31'].copy()
daily_modern_lockdown = uk_daily.loc['2020-01-01':'2020-12-31'].copy()
daily_modern_post_lockdown = uk_daily.loc['2021-01-01':].copy()





eda_utils.plot_boxplot_periods(
    dfs=[
        daily_modern_pre_covid,
        daily_modern_lockdown,
        daily_modern_post_lockdown
    ],
    labels=[
        'Pre-Covid',
        'Lockdown',
        'Post-Lockdown'
    ],
    col='n_collisions',
    save_path=EDA_DIR / 'boxplot_uk_periods.png',
    title='Comparison of Daily Collisions Across Periods'
)


# ------------------------------
# Geospatial plots - LAD choropleth original (without dissolving London LADs)
# ------------------------------


# Load LAD boundaries
lad = geo_utils.load_lad_boundaries('../0_data_raw/lad_2023/LAD_DEC_2023_UK_BGC.shp')
lad.head()
lad.plot(figsize=(6,8))


# Convert collisions to GeoDataFrame
gdf = geo_utils.collisions_to_gdf(collisions)

# Spatial join
joined_original = geo_utils.assign_collisions_to_lad(
            gdf, 
            lad, 
            predicate='intersects')

# Count collisions per LAD
counts_original = geo_utils.count_collisions_by_lad(joined_original)

# Plot choropleth
geo_utils.plot_lad_choropleth(lad, 
                              counts_original, 
                              title='Collisions per Local Authority District (Original)',
                              save_path=EDA_DIR / 'lad_choropleth_original.png')

# ------------------------------
# Geospatial plots - LAD choropleth dissolving London LADs into a single geometry
# ------------------------------

# List of London LADs for later filtering
LONDON_LADS = [
    'Camden','Greenwich','Hackney','Hammersmith and Fulham','Islington',
    'Kensington and Chelsea','Lambeth','Lewisham','Southwark','Tower Hamlets',
    'Wandsworth','Westminster','Barking and Dagenham','Barnet','Bexley',
    'Brent','Bromley','Croydon','Ealing','Enfield','Haringey','Harrow',
    'Havering','Hillingdon','Hounslow','Kingston upon Thames','Merton',
    'Newham','Redbridge','Richmond upon Thames','Sutton','Waltham Forest',
    'City of London'
]

# Separate London and rest of UK for later plotting
lad_london = lad[lad['LAD23NM'].isin(LONDON_LADS)]
lad_rest   = lad[~lad['LAD23NM'].isin(LONDON_LADS)]

# Dissolve London LADs into a single geometry for better visualization
london_dissolved = lad_london.dissolve(
    by=lambda _: "Greater London",
    as_index=False
)

# Reconstruct the full LAD GeoDataFrame with the dissolved London geometry
lad_custom_greaterlondon = pd.concat(
    [lad_rest, london_dissolved],
    ignore_index=True
)

# Spatial join
joined_greaterlondon = geo_utils.assign_collisions_to_lad(
            gdf, 
            lad_custom_greaterlondon, 
            predicate='intersects')

# Count collisions per LAD
counts_greaterlondon = geo_utils.count_collisions_by_lad(joined_greaterlondon)

# Plot choropleth
geo_utils.plot_lad_choropleth(
    lad_custom_greaterlondon, 
    counts_greaterlondon, 
    title='Collisions per Local Authority District (Greater London)',
    save_path=EDA_DIR / 'lad_choropleth_greaterlondon.png')


# ------------------------------
# Geospatial plots - LAD choropleth dissolving London LADs into 8 zones
# ------------------------------


LONDON_ZONES = {
    # Central
    "Central London": [
        "City of London",
        "Westminster",
        "Camden",
        "Islington",
        "Kensington and Chelsea"
    ],

    # North
    "North London": [
        "Barnet", "Enfield", "Haringey"
    ],

    # North-West
    "North West London": [
        "Brent", "Harrow"
    ],

    # West
    "West London": [
        "Ealing", "Hammersmith and Fulham", "Hillingdon", "Hounslow"
    ],

    # South-West
    "South West London": [
        "Richmond upon Thames", "Kingston upon Thames",
        "Merton", "Wandsworth"
    ],

    # South
    "South London": [
        "Lambeth", "Southwark", "Lewisham", "Croydon", "Sutton"
    ],

    # South-East
    "South East London": [
        "Greenwich", "Bexley", "Bromley"
    ],

    # East
    "East London": [
        "Newham", "Tower Hamlets", "Hackney", "Waltham Forest",
        "Barking and Dagenham", "Havering", "Redbridge"
    ]
}


lad_custom_londonzones = geo_utils.aggregate_london_by_zone(lad, LONDON_ZONES)



# Reconstruct the full LAD GeoDataFrame with the dissolved London geometry
lad_custom_londonzones = pd.concat(
    [lad_rest, lad_custom_londonzones],
    ignore_index=True
)

# Spatial join
joined_londonzones = geo_utils.assign_collisions_to_lad(
            gdf, 
            lad_custom_londonzones, 
            predicate='intersects')

# Count collisions per LAD
#counts_londonzones = geo_utils.count_collisions_by_lad(joined_londonzones)

counts_londonzones = (
    joined_londonzones
    .drop_duplicates(subset=['collision_index', 'LAD23NM'])
    .groupby('LAD23NM')['collision_index']
    .nunique()
    .reset_index(name='n_collisions')
)


# Plot choropleth
geo_utils.plot_lad_choropleth(
    lad_custom_londonzones, 
    counts_londonzones, 
    title='Collisions per Local Authority District (London Zones)',
    save_path=EDA_DIR / 'lad_choropleth_londonzones.png')



print('Total collisions in each version:')
print('Original LADs:', counts_original['n_collisions'].sum())
print('Greater London dissolved:', counts_greaterlondon['n_collisions'].sum())
print('London zones dissolved:', counts_londonzones['n_collisions'].sum())

# ------------------------------
# Graphs of fatal collision clusters in the UK
# ------------------------------

# Plot of fatal collision clusters in the UK
collisions['decade'] = (collisions['date'].dt.year // 10) * 10

# To visualize the spatial distribution of fatal collisions, 
# we can create a sample of the data to avoid overcrowding the plot.
#  We will take a random sample of 1% of the collisions, stratified by decade to ensure we have representation from each time period.
SAMPLE_FRAC = 0.01  # 1% del total

collisions_sample = collisions.sample(
    frac=SAMPLE_FRAC,
    random_state=42
)

print('Full collisions:', collisions.shape)
print('Sample collisions:', collisions_sample.shape)



(
    collisions_sample['decade']
    .value_counts(normalize=True)
    .sort_index()
)


geo_utils.plot_uk_fatal_clusters_lad(
    collisions=collisions_sample,
    lad_gdf=lad,
    save_path=EDA_DIR / 'uk_fatal_clusters.png',
    title=f'UK collisions 1979-2024 (1% sample)'
)

# Plot clusters by decade

decades = sorted(collisions_sample['decade'].dropna().unique())

for dec in decades:
    df_decade = collisions_sample[collisions_sample['decade'] == dec]

    print(f'{dec}s -> {df_decade.shape[0]} points')

    geo_utils.plot_uk_fatal_clusters_lad(
        collisions=df_decade,
        lad_gdf=lad,   # tu LAD ya cargado fuera
        lon_col='new_longitude',
        lat_col='new_latitude',
        save_path=EDA_DIR / f'uk_fatal_clusters_{int(dec)}s.png',
        title=f'UK collisions  (1% sample) ({int(dec)}s)'
    )


collisions['decade'].value_counts().sort_index()


# We filter points with valid coordinates and create a GeoDataFrame for the spatial join

import geopandas as gpd
# Build UK polygon from all LAD geometries
uk_polygon = lad.geometry.unary_union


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
    gdf_bbox.geometry.within(uk_polygon)
].copy()

# aggregate by decade again after cleaning
collisions_clean['decade'] = (collisions_clean['date'].dt.year // 10) * 10

# create a sample of the cleaned collisions data for plotting
new_collisions_sample = collisions_clean.sample(frac=0.01, random_state=42)


geo_utils.plot_uk_fatal_clusters_lad(
    collisions=new_collisions_sample,
    lad_gdf=lad,
    save_path=EDA_DIR / 'uk_fatal_clusters_cleaned.png',
    title=f'UK collisions 1979-2024 (1% sample)'
)

# plot clusters by decade with the cleaned data
for dec in sorted(new_collisions_sample['decade'].unique()):
    df_dec = new_collisions_sample[new_collisions_sample["decade"] == dec]

    geo_utils.plot_uk_fatal_clusters_lad(
        collisions=df_dec,
        lad_gdf=lad,
        lon_col='new_longitude',
        lat_col='new_latitude',
        save_path=EDA_DIR / f'uk_fatal_clusters_cleaned_{int(dec)}s.png',
        title=f'UK collisions sample 1% (cleaned) ({int(dec)}s)'
    )


# ------------------------------
# Police force clusters plot - Not working
# ------------------------------

met = collisions_clean[collisions_clean['police_force'] == 1]
wm  = collisions_clean[collisions_clean['police_force'] == 20]
wy  = collisions_clean[collisions_clean['police_force'] == 13]


fig, ax = plt.subplots(figsize=(10, 12))

lad.plot(ax=ax, facecolor='none', edgecolor='lightgrey', linewidth=0.5)

met.plot(ax=ax, markersize=2, color='red', alpha=0.6)
wm.plot(ax=ax, markersize=2, color='blue', alpha=0.6)
wy.plot(ax=ax, markersize=2, color='green', alpha=0.6)

legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='Metropolitan Police',
           markerfacecolor='red', markersize=6),
    Line2D([0], [0], marker='o', color='w', label='West Midlands',
           markerfacecolor='blue', markersize=6),
    Line2D([0], [0], marker='o', color='w', label='West Yorkshire',
           markerfacecolor='green', markersize=6),
]

ax.legend(handles=legend_elements, title="Police Force")
ax.set_title("Collisions : Metropolitan vs West Midlands vs West Yorkshire")

plt.show()


met.total_bounds
wy.total_bounds
wm.total_bounds


collisions_clean["police_force"].value_counts().sort_index()
collisions_clean.geometry.head()


# ------------------------------
# Police force clusters plot  
# ------------------------------

# Metropolitan Police (1), West Midlands (20) and West Yorkshire (13) are the three police forces with the highest number 
# of collisions in the dataset. We can plot their spatial distribution to see if there are any noticeable clusters or patterns.
london_districts = [f'E090000{i:02d}' for i in range(1, 34)]

met = collisions_clean[
    collisions_clean['local_authority_ons_district'].isin(london_districts)
]

wm_districts = [
    'E08000025', 'E08000026', 'E08000027',
    'E08000028', 'E08000029', 'E08000030', 'E08000031'
]

wm = collisions_clean[
    collisions_clean['local_authority_ons_district'].isin(wm_districts)
]


wy_districts = [
    'E08000032', 'E08000033', 'E08000034',
    'E08000035', 'E08000036'
]

wy = collisions_clean[
    collisions_clean['local_authority_ons_district'].isin(wy_districts)
]



fig, ax = plt.subplots(figsize=(10, 12))

lad.plot(ax=ax, facecolor='none', edgecolor='lightgrey', linewidth=0.5)

met.plot(ax=ax, markersize=2, color='red', alpha=0.6)
wm.plot(ax=ax, markersize=2, color='blue', alpha=0.6)
wy.plot(ax=ax, markersize=2, color='green', alpha=0.6)

legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='Metropolitan Police',
           markerfacecolor='red', markersize=6),
    Line2D([0], [0], marker='o', color='w', label='West Midlands',
           markerfacecolor='blue', markersize=6),
    Line2D([0], [0], marker='o', color='w', label='West Yorkshire',
           markerfacecolor='green', markersize=6),
]

ax.legend(handles=legend_elements, title="Police Force")
ax.set_title("Collisions : Metropolitan vs West Midlands vs West Yorkshire")

plt.show()



# plot_utils.plot_zoom(met, 'Collisions in London (Metropolitan Police)', 'red', lad)
# plot_utils.plot_zoom(wm, 'Collisions in West Midlands', 'blue', lad)
# plot_utils.plot_zoom(wy, 'Collisions in West Yorkshire', 'green', lad)



met_fatal = met[met['collision_severity'] == 1]
met_nonfatal = met[met['collision_severity'] != 1]

wm_fatal = wm[wm['collision_severity'] == 1]
wm_nonfatal = wm[wm['collision_severity'] != 1]

wy_fatal = wy[wy['collision_severity'] == 1]
wy_nonfatal = wy[wy['collision_severity'] != 1]





plot_utils.plot_zoom_fatal(met_fatal, met_nonfatal, 'London (Metropolitan Police)', 'red', lad)
plot_utils.plot_zoom_fatal(wm_fatal, wm_nonfatal, 'West Midlands', 'blue', lad)
plot_utils.plot_zoom_fatal(wy_fatal, wy_nonfatal, 'West Yorkshire', 'green', lad)



met_s = plot_utils.sample_region(met, 20000)
wm_s = plot_utils.sample_region(wm, 20000)
wy_s = plot_utils.sample_region(wy, 20000)


plot_utils.plot_zoom_fatal(
    met_fatal.sample(min(5000, len(met_fatal)), random_state=42),
    met_nonfatal.sample(min(20000, len(met_nonfatal)), random_state=42),
    'London (Metropolitan Police)',
    'red',
    lad
)

plot_utils.plot_zoom_fatal(
    wm_fatal.sample(min(5000, len(wm_fatal)), random_state=42),
    wm_nonfatal.sample(min(20000, len(wm_nonfatal)), random_state=42),
    'West Midlands',
    'blue',
    lad
)

plot_utils.plot_zoom_fatal(
    wy_fatal.sample(min(5000, len(wy_fatal)), random_state=42),
    wy_nonfatal.sample(min(20000, len(wy_nonfatal)), random_state=42),
    'West Yorkshire',
    'green',
    lad
)



# ------------------------------
# SNR roads plot
# ------------------------------
# Load ROAD boundaries
roads = geo_utils.load_roads('../0_data_raw/snr')


roads.head()
roads.plot(figsize=(6,8))

len(roads)


fig, ax = plt.subplots(figsize=(10, 12))

lad.plot(ax=ax, facecolor='none', edgecolor='grey', linewidth=0.5)
roads.plot(ax=ax, linewidth=0.3, color='red')

ax.set_title('RoadLink sobre LAD boundaries')
plt.show()

roads.columns

motorways = roads[roads["class"] == 'Motorway']

a_trunk = roads[
    (roads["class"] == 'A Road') &
    (roads["trunkRoad"] == 'Yes')
]

srn = pd.concat([motorways, a_trunk], ignore_index=True)

srn['class'].value_counts()
srn['trunkRoad'].value_counts()


import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 12))

# LAD boundaries
lad.plot(ax=ax, facecolor='none', edgecolor='lightgrey', linewidth=0.5)

# SRN roads
srn.plot(ax=ax, linewidth=0.6, color='red')

ax.set_title('SRN (Motorways + Trunk A-roads) sobre LAD boundaries')
plt.show()



