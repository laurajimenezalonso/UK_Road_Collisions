from pathlib import Path
import sys
import pandas as pd
import duckdb

# Ensure repo root is on sys.path so `util_functions` can be imported
# This uses the script's location to compute the repo root path
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
    
import util_functions.plotting_functions as plot_utils


# lsoa_details=pd.read_csv('../0_data_raw/ons/LSOA_DEC_2021_EW_NC_v3_8014362560031301169.csv')

# ------------------------------
# Parameters and paths
# ------------------------------
# Define data directories
DATA_RAW_DIR = Path('../0_data_raw/accidents')
DATA_CLEAN_DIR = Path('../1_data_clean')

# Define file paths
path_collisions = DATA_RAW_DIR / 'collisions.csv'
# path_vehicles = DATA_RAW_DIR / 'vehicles.csv'
# path_casualties = DATA_RAW_DIR / 'casualties.csv'

# Years to include
YEAR_MIN = 2018
YEAR_MAX = 2024  # inclusive


# ------------------------------
# Create filtered views of collisions
# ------------------------------
duckdb.sql(f'''
    CREATE OR REPLACE VIEW collisions_v AS
    SELECT c.*
    FROM '{path_collisions}' AS c
    WHERE
        collision_year >= {YEAR_MIN}
        AND collision_year <= {YEAR_MAX};
''')

# ------------------------------
# explore collision_severity
# target variable
# ------------------------------

COLLISION_SEVERITY_QUERY = '''
SELECT
    collision_severity,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY collision_severity
'''

duckdb.sql(COLLISION_SEVERITY_QUERY).df()

# Define the label mapping
label_collision_severity = {
    1: "Fatal",
    2: "Serious",
    3: "Slight",
    -1: "Data missing or out of range"
}

# Aggregation query for collision_severity
COLLISION_SEVERITY_AGG_QUERY = '''
SELECT
    CASE
        WHEN collision_severity = 1 THEN 'Fatal'
        WHEN collision_severity = 2 THEN 'Serious'
        WHEN collision_severity = 3 THEN 'Slight'
        ELSE 'Data missing or out of range'
    END AS collision_severity_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY collision_severity_group
ORDER BY n DESC
'''
# Execute and get DF
df_collision_severity = duckdb.sql(COLLISION_SEVERITY_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_collision_severity,
                          'n',
                          'collision_severity_group')

# ------------------------------
# explore police_force
# ------------------------------
POLICE_FORCE_QUERY = '''
SELECT
    police_force,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY police_force
ORDER BY n DESC
'''
duckdb.sql(POLICE_FORCE_QUERY).df()



# Define the label mapping
# label_police_force = {
#    1: "Metropolitan Police",   
#    3: "Cumbria",
#    4: "Lancashire",
#    5: "Merseyside",
#    6: "Greater Manchester",
#    7: "Cheshire",
#    10: "Northumbria",
#    11: "Durham",
#    12: "North Yorkshire",
#    13: "West Yorkshire",
#    14: "South Yorkshire",
#    16: "Humberside",
#    17: "Cleveland",
#    20: "West Midlands",
#    21: "Staffordshire",
#    22: "West Mercia",
#    23: "Warwickshire",
#    30: "Derbyshire",
#    31: "Nottinghamshire",
#    32: "Lincolnshire",
#    33: "Leicestershire",
#    34: "Northamptonshire",
#    35: "Cambridgeshire",
#    36: "Norfolk",
#    37: "Suffolk",
#    40: "Bedfordshire",
#    41: "Hertfordshire",
#    42: "Essex",
#    43: "Thames Valley",
#    44: "Hampshire",
#    45: "Surrey",
#    46: "Kent",
#    47: "Sussex",
#    48: "City of London",
#    50: "Devon and Cornwall",
#    52: "Avon and Somerset",
#    53: "Gloucestershire",
#    54: "Wiltshire",
#    55: "Dorset",
#    60: "North Wales",
#    61: "Gwent",
#    62: "South Wales",
#    63: "Dyfed-Powys",
# }

# Aggregation query for police_force
POLICE_FORCE_AGG_QUERY = '''
SELECT
    CASE
        WHEN police_force = 1 THEN 'Metropolitan Police'
        WHEN police_force = 3 THEN 'Cumbria'
        WHEN police_force = 4 THEN 'Lancashire'
        WHEN police_force = 5 THEN 'Merseyside'
        WHEN police_force = 6 THEN 'Greater Manchester'
        WHEN police_force = 7 THEN 'Cheshire'
        WHEN police_force = 10 THEN 'Northumbria'
        WHEN police_force = 11 THEN 'Durham'
        WHEN police_force = 12 THEN 'North Yorkshire'
        WHEN police_force = 13 THEN 'West Yorkshire'
        WHEN police_force = 14 THEN 'South Yorkshire'
        WHEN police_force = 16 THEN 'Humberside'
        WHEN police_force = 17 THEN 'Cleveland'
        WHEN police_force = 20 THEN 'West Midlands'
        WHEN police_force = 21 THEN 'Staffordshire'
        WHEN police_force = 22 THEN 'West Mercia'
        WHEN police_force = 23 THEN 'Warwickshire'
        WHEN police_force = 30 THEN 'Derbyshire'
        WHEN police_force = 31 THEN 'Nottinghamshire'
        WHEN police_force = 32 THEN 'Lincolnshire'
        WHEN police_force = 33 THEN 'Leicestershire'
        WHEN police_force = 34 THEN 'Northamptonshire'
        WHEN police_force = 35 THEN 'Cambridgeshire'
        WHEN police_force = 36 THEN 'Norfolk'
        WHEN police_force = 37 THEN 'Suffolk'
        WHEN police_force = 40 THEN 'Bedfordshire'
        WHEN police_force = 41 THEN 'Hertfordshire'
        WHEN police_force = 42 THEN 'Essex'
        WHEN police_force = 43 THEN 'Thames Valley'
        WHEN police_force = 44 THEN 'Hampshire'
        WHEN police_force = 45 THEN 'Surrey'
        WHEN police_force = 46 THEN 'Kent'
        WHEN police_force = 47 THEN 'Sussex'
        WHEN police_force = 48 THEN 'City of London'
        WHEN police_force = 50 THEN 'Devon and Cornwall'
        WHEN police_force = 52 THEN 'Avon and Somerset'
        WHEN police_force = 53 THEN 'Gloucestershire'
        WHEN police_force = 54 THEN 'Wiltshire'
        WHEN police_force = 55 THEN 'Dorset'
        WHEN police_force = 60 THEN 'North Wales'
        WHEN police_force = 61 THEN 'Gwent'
        WHEN police_force = 62 THEN 'South Wales'
        WHEN police_force = 63 THEN 'Dyfed-Powys'
        ELSE 'Rest of UK or Unknown'
    END AS police_force_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_police_force = duckdb.sql(POLICE_FORCE_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_police_force, 'n', 'police_force_group')

import pandas as pd
# ------------------------------
# Group smaller categories into "Other"
# ------------------------------
TOP_N = 12  # number of individual forces to show

df_sorted = df_police_force.sort_values('n', ascending=False).reset_index(drop=True)

top = df_sorted.iloc[:TOP_N].copy()
rest = df_sorted.iloc[TOP_N:]

other_row = pd.DataFrame([{
    'police_force_group': 'Other',
    'n': rest['n'].sum(),
    'pct': round(rest['pct'].sum(), 2)
}])

df_police_force_grouped = pd.concat([top, other_row], ignore_index=True)

# Plotting
plot_utils.plot_variable_distribution_old(df_police_force_grouped, 'n', 'police_force_group')


# ------------------------------
# explore number_of_vehicles
# ------------------------------
N_VEHICLES_QUERY = '''
SELECT
    number_of_vehicles,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY number_of_vehicles
ORDER BY n DESC
'''
duckdb.sql(N_VEHICLES_QUERY).df()

# Aggregation query for number_of_vehicles
N_VEHICLES_AGG_QUERY = '''
SELECT
    CASE
        
        WHEN number_of_vehicles = 1 THEN '1'
        WHEN number_of_vehicles = 2 THEN '2'
        WHEN number_of_vehicles = 3 THEN '3'
        WHEN number_of_vehicles >=4 THEN 'More than 3'
        ELSE 'Unknown'
    END AS number_vehicles_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_n_vehicles = duckdb.sql(N_VEHICLES_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_n_vehicles, 'n', 'number_vehicles_group')


# ------------------------------
# explore number_of_casualties
# ------------------------------
N_CASUALTIES_QUERY = '''
SELECT
    number_of_casualties,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY number_of_casualties
ORDER BY n DESC
'''
duckdb.sql(N_CASUALTIES_QUERY).df()

# Aggregation query for number_of_casualties
N_CASUALTIES_AGG_QUERY = '''
SELECT
    CASE
        
        WHEN number_of_casualties = 1 THEN '1'
        WHEN number_of_casualties = 2 THEN '2'
        WHEN number_of_casualties = 3 THEN '3'
        WHEN number_of_casualties >=4 THEN 'More than 3'
        ELSE 'Unknown'
    END AS number_casualties_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_n_casualties = duckdb.sql(N_CASUALTIES_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_n_casualties, 'n', 'number_casualties_group')

# ------------------------------
# explore day_of_week
# ------------------------------
DAY_OF_WEEK_QUERY = '''
SELECT
    day_of_week,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY day_of_week
ORDER BY n DESC
'''

duckdb.sql(DAY_OF_WEEK_QUERY).df()

# define label mapping
# label_day_of_week = {
#    1: "Sunday",
#    2: "Monday",
#    3: "Tuesday",
#    4: "Wednesday",
#    5: "Thursday",
#    6: "Friday",
#    7: "Saturday",
# }

# Aggregation query for day_of_week
DAY_OF_WEEK_AGG_QUERY = '''
SELECT
    CASE
        WHEN day_of_week = 1 THEN 'Sunday'
        WHEN day_of_week = 2 THEN 'Monday'
        WHEN day_of_week = 3 THEN 'Tuesday'
        WHEN day_of_week = 4 THEN 'Wednesday'
        WHEN day_of_week = 5 THEN 'Thursday'
        WHEN day_of_week = 6 THEN 'Friday'
        WHEN day_of_week = 7 THEN 'Saturday'
        ELSE 'Unknown'
    END AS day_of_week_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY day_of_week_group
ORDER BY n DESC
'''
# Execute and get DF
df_day_of_week = duckdb.sql(DAY_OF_WEEK_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_day_of_week, 'n', 'day_of_week_group')    

# ------------------------------
# explore road_type
# ------------------------------
ROAD_TYPE_QUERY = '''
SELECT
    road_type,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY road_type
ORDER BY n DESC
'''

duckdb.sql(ROAD_TYPE_QUERY).df()

# Define the label mapping
# label_road_type = {
#    1: "Roundabout",
#    2: "One way street",
#    3: "Dual carriageway",
#    6: "Single carriageway",
#    7: "Slip road",
#    9: "Unknown",
#    12: "One way street/Slip road",
#    -1: "Data missing or out of range"
# }


# Aggregation query for road_type
ROAD_TYPE_AGG_QUERY = '''
SELECT
    CASE
        WHEN road_type = 1 THEN 'Roundabout'
        WHEN road_type in (2,6,7,12) THEN 'One way street'
        WHEN road_type = 3 THEN 'Dual carriageway'
        ELSE 'Data missing or out of range'
    END AS road_type_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_road_type = duckdb.sql(ROAD_TYPE_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_road_type, 'n', 'road_type_group')


# ------------------------------
# explore speed_limit
# ------------------------------
SPEED_LIMIT_QUERY = '''
SELECT
    speed_limit,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY speed_limit
ORDER BY n DESC
'''

df_speed_limit = duckdb.sql(SPEED_LIMIT_QUERY).df()
df_plot = df_speed_limit.sort_values(by='speed_limit').reset_index(drop=True)


plot_utils.plot_variable_distribution_old(df_plot, 'speed_limit', 'n')


# ------------------------------
# explore first_road_class
# ------------------------------
FIRST_ROAD_CLASS_QUERY = '''
SELECT
    first_road_class,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY first_road_class
ORDER BY n DESC
'''
duckdb.sql(FIRST_ROAD_CLASS_QUERY).df()

# Define the label mapping
# label_first_road_class = {
#    1: "Motorway",
#    2: "A(M) road",
#    3: "A road",
#    4: "B road",
#    5: "C road",
#    6: "Unclassified",
#    -1: "Unknown",
# }

# Aggregation query for first_road_class
FIRST_ROAD_CLASS_AGG_QUERY = '''
SELECT
    CASE
        WHEN first_road_class = 1 THEN 'Motorway'
        WHEN first_road_class = 2 THEN 'A(M) road'
        WHEN first_road_class = 3 THEN 'A road'
        WHEN first_road_class = 4 THEN 'B road'
        WHEN first_road_class = 5 THEN 'C road'
        WHEN first_road_class = 6 THEN 'Unclassified'
        ELSE 'Unknown'
    END AS first_road_class_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_first_road_class = duckdb.sql(FIRST_ROAD_CLASS_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_first_road_class, 'n', 'first_road_class_group')

# ------------------------------
# explore first_road_number
# ------------------------------
FIRST_ROAD_NUMBER_QUERY = '''
SELECT
    first_road_number,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY first_road_number
ORDER BY n DESC
'''
duckdb.sql(FIRST_ROAD_NUMBER_QUERY).df()


# no aporta nada relevante a priori, no se hace agregacion ni plot

# ------------------------------
# explore junction_detail
# ------------------------------
JUNCTION_DETAIL_QUERY = '''
SELECT
    junction_detail,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY junction_detail
ORDER BY n DESC
'''
duckdb.sql(JUNCTION_DETAIL_QUERY).df()

# Define the label mapping
# label_junction_detail = {
#    0: "Not at junction or within 20 metres",
#    13: "T or staggered junction",
#    16: "Crossroads",
#    17: "Junction with more than four arms (not roundabout)",
#    18: "Using private drive or entrance",
#    99: "unknown (self reported)",
#    -1: "Data missing or out of range"
# }

# Aggregation query for junction_detail
JUNCTION_DETAIL_AGG_QUERY = '''
SELECT
    CASE
        WHEN junction_detail = 0 THEN 'Not at junction or within 20 metres'
        WHEN junction_detail = 13 THEN 'T or staggered junction'
        WHEN junction_detail = 16 THEN 'Crossroads'
        WHEN junction_detail = 17 THEN 'Junction with more than four arms (not roundabout)'
        WHEN junction_detail = 18 THEN 'Using private drive or entrance'
        WHEN junction_detail = 99 THEN 'unknown (self reported)'
        ELSE 'Data missing or out of range'
    END AS junction_detail_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY junction_detail_group
ORDER BY n DESC
'''
# Execute and get DF
df_junction_detail = duckdb.sql(JUNCTION_DETAIL_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_junction_detail, 'n', 'junction_detail_group')

# ------------------------------
# explore junction_control
# ------------------------------
JUNCTION_CONTROL_QUERY = '''
SELECT
    junction_control,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY junction_control
ORDER BY n DESC
'''
duckdb.sql(JUNCTION_CONTROL_QUERY).df()

# Define the label mapping
# label_junction_control = {
#    0: "Not at junction or within 20 metres",
#    1: "Authorised person",
#    2: "Auto traffic signal",
#    3: "Stop sign",
#    4: "Give way or uncontrolled",
#    9: "unknown (self reported)",
#    -1: "Data missing or out of range"
# }

# Aggregation query for junction_control
JUNCTION_CONTROL_AGG_QUERY = '''
SELECT
    CASE
        WHEN junction_control = 0 THEN 'Not at junction or within 20 metres'
        WHEN junction_control = 1 THEN 'Authorised person'
        WHEN junction_control = 2 THEN 'Auto traffic signal'
        WHEN junction_control = 3 THEN 'Stop sign'
        WHEN junction_control = 4 THEN 'Give way or uncontrolled'
        WHEN junction_control = 9 THEN 'unknown (self reported)'
        ELSE 'Data missing or out of range'
    END AS junction_control_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY junction_control_group
ORDER BY n DESC
'''
# Execute and get DF
df_junction_control = duckdb.sql(JUNCTION_CONTROL_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_junction_control, 'n', 'junction_control_group')

# ------------------------------
# explore pedestrian_crossing
# ------------------------------
PEDESPEDESTRIAN_CROSSING_QUERY = '''
SELECT
    pedestrian_crossing,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY pedestrian_crossing
ORDER BY n DESC
'''
duckdb.sql(PEDESPEDESTRIAN_CROSSING_QUERY).df()

# Define the label mapping
# label_pedestrian_crossing = {
#    0: "No physical crossing facility within 50m",
#    11: "Human crossing control by school crossing patrol",
#    12: "Human crossing control by other authorised person",           
#    13: "Zebra crossing",
#    14: "Pedestrian light crossing (pelican or puffin or toucan or similar)",
#    15: "Pedestrian phase at traffic signal",
#    16: "Footbridge or subway",
#    17: "Central refuge - no other controls",
#    99: "unknown (self reported)",
#    -1: "Data missing or out of range"
# }

# Aggregation query for pedestrian_crossing
PEDESPEDESTRIAN_CROSSING_AGG_QUERY = '''
SELECT
    CASE
        WHEN pedestrian_crossing = 0 THEN 'No physical crossing facility within 50m'
        WHEN pedestrian_crossing IN (11,12) THEN 'Human crossing control'
        WHEN pedestrian_crossing = 13 THEN 'Zebra crossing'
        WHEN pedestrian_crossing = 14 THEN 'Pedestrian light crossing (pelican or puffin or toucan or similar)'
        WHEN pedestrian_crossing = 15 THEN 'Pedestrian phase at traffic signal'
        WHEN pedestrian_crossing = 16 THEN 'Footbridge or subway'
        WHEN pedestrian_crossing = 17 THEN 'Central refuge - no other controls'
        WHEN pedestrian_crossing = 99 THEN 'unknown (self reported)'
        ELSE 'Data missing or out of range'
    END AS pedestrian_crossing_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY pedestrian_crossing_group
ORDER BY n DESC
'''

# Execute and get DF
df_pedestrian_crossing = duckdb.sql(PEDESPEDESTRIAN_CROSSING_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_pedestrian_crossing, 'n', 'pedestrian_crossing_group')

# ------------------------------
# explore light_conditions
# ------------------------------
LIGHT_CONDITIONS_QUERY = '''
SELECT
    light_conditions,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY light_conditions
ORDER BY n DESC
'''
duckdb.sql(LIGHT_CONDITIONS_QUERY).df()

# Define the label mapping
# label_light_conditions = {
#    1: "Daylight",
#    4: "Darkness - lights lit",
#    5: "Darkness - lights unlit",      
#    6: "Darkness - no lighting",
#    7: "Darkness - lighting unknown",
#    -1: "Data missing or out of range"
# }

# Aggregation query for light_conditions
LIGHT_CONDITIONS_AGG_QUERY = '''
SELECT
    CASE
        WHEN light_conditions = 1 THEN 'Daylight'
        WHEN light_conditions = 4 THEN 'Darkness - lights lit'
        WHEN light_conditions = 5 THEN 'Darkness - lights unlit'      
        WHEN light_conditions = 6 THEN 'Darkness - no lighting'
        WHEN light_conditions = 7 THEN 'Darkness - lighting unknown'
        ELSE 'Data missing or out of range'
    END AS light_conditions_group,  
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY light_conditions_group
ORDER BY n DESC
'''
# Execute and get DF
df_light_conditions = duckdb.sql(LIGHT_CONDITIONS_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_light_conditions, 'n', 'light_conditions_group') 

# ------------------------------
# explore weather_conditions
# ------------------------------
WEATHER_CONDITIONS_QUERY = '''
SELECT
    weather_conditions,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY weather_conditions
ORDER BY n DESC
'''
duckdb.sql(WEATHER_CONDITIONS_QUERY).df()

# Define the label mapping
# label_weather_conditions = {
#    1: "Fine no high winds",
#    2: "Raining no high winds",
#    3: "Snowing no high winds",
#    4: "Fine + high winds",
#    5: "Raining + high winds",
#    6: "Snowing + high winds",
#    7: "Fog or mist",
#    8: "Other",
#    9: "Unknown",
#    -1: "Data missing or out of range"
# }

# Aggregation query for weather_conditions
WEATHER_CONDITIONS_AGG_QUERY = '''
SELECT
    CASE        
        WHEN weather_conditions = 1 THEN 'Fine no high winds'
        WHEN weather_conditions = 2 THEN 'Raining no high winds'
        WHEN weather_conditions = 3 THEN 'Snowing no high winds'                
        WHEN weather_conditions = 4 THEN 'Fine + high winds'
        WHEN weather_conditions = 5 THEN 'Raining + high winds'
        WHEN weather_conditions = 6 THEN 'Snowing + high winds'
        WHEN weather_conditions = 7 THEN 'Fog or mist'
        WHEN weather_conditions = 8 THEN 'Other'
        WHEN weather_conditions = 9 THEN 'Unknown'
        ELSE 'Data missing or out of range'
    END AS weather_conditions_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY weather_conditions_group
ORDER BY n DESC
'''
# Execute and get DF        
df_weather_conditions = duckdb.sql(WEATHER_CONDITIONS_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_weather_conditions, 'n', 'weather_conditions_group')

# ------------------------------
# explore road_surface_conditions
# ------------------------------
ROAD_SURFACE_CONDITIONS_QUERY = '''
SELECT
    road_surface_conditions,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY road_surface_conditions
ORDER BY n DESC
'''
duckdb.sql(ROAD_SURFACE_CONDITIONS_QUERY).df()


# Define the label mapping
# label_road_surface_conditions = {
#    1: "Dry",
#    2: "Wet or damp",
#    3: "Snow",
#    4: "Frost or ice",
#    5: "Flood over 3cm. deep",
#    6: "Oil or diesel",
#    7: "Mud",
#    9: "Unknown",
#    -1: "Data missing or out of range"
# }

# Aggregation query for road_surface_conditions
ROAD_SURFACE_CONDITIONS_AGG_QUERY = '''
SELECT
    CASE   
        WHEN road_surface_conditions = 1 THEN 'Dry'
        WHEN road_surface_conditions = 2 THEN 'Wet or damp'
        WHEN road_surface_conditions = 3 THEN 'Snow'
        WHEN road_surface_conditions = 4 THEN 'Frost or ice'
        WHEN road_surface_conditions = 5 THEN 'Flood over 3cm. deep'
        WHEN road_surface_conditions = 6 THEN 'Oil or diesel'
        WHEN road_surface_conditions = 7 THEN 'Mud'
        WHEN road_surface_conditions = 8 THEN 'Other'
        WHEN road_surface_conditions = 9 THEN 'Unknown'
        ELSE 'Data missing or out of range'
    END AS road_surface_conditions_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY road_surface_conditions_group
ORDER BY n DESC
'''
# Execute and get DF        
df_road_surface_conditions = duckdb.sql(ROAD_SURFACE_CONDITIONS_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_road_surface_conditions, 'n', 'road_surface_conditions_group')

# ------------------------------
# explore special_conditions_at_site
# ------------------------------
SPECIAL_CONDITIONS_AT_SITE_QUERY = '''
SELECT
    special_conditions_at_site,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY special_conditions_at_site
ORDER BY n DESC
'''
duckdb.sql(SPECIAL_CONDITIONS_AT_SITE_QUERY).df()

# Define the label mapping
# label_special_conditions_at_site = {
#    0: "None",
#    1: "Auto traffic signal - out",
#    2: "Auto signal part defective",       
#    3: "Road sign or marking defective or obscured",
#    4: "Roadworks",
#    5: "Road surface defective",
#    6: "Oil or diesel",
#    7: "Mud",
#    9: "unknown (self reported)",
#    -1: "Data missing or out of range"
# }

# Aggregation query for special_conditions_at_site
SPECIAL_CONDITIONS_AT_SITE_AGG_QUERY = '''
SELECT
    CASE
        WHEN special_conditions_at_site = 0 THEN 'None'
        WHEN special_conditions_at_site = 1 THEN 'Auto traffic signal - out'
        WHEN special_conditions_at_site = 2 THEN 'Auto signal part defective'
        WHEN special_conditions_at_site = 3 THEN 'Road sign or marking defective or obscured'
        WHEN special_conditions_at_site = 4 THEN 'Roadworks'
        WHEN special_conditions_at_site = 5 THEN 'Road surface defective'
        WHEN special_conditions_at_site = 6 THEN 'Oil or diesel'
        WHEN special_conditions_at_site = 7 THEN 'Mud'
        WHEN special_conditions_at_site = 9 THEN 'unknown (self reported)'
        ELSE 'Data missing or out of range'
    END AS special_conditions_at_site_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY special_conditions_at_site_group
ORDER BY n DESC
'''
# Execute and get DF        
df_special_conditions_at_site = duckdb.sql(SPECIAL_CONDITIONS_AT_SITE_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_special_conditions_at_site, 'n', 'special_conditions_at_site_group') 

# ------------------------------
# explore carriageway_hazards
# ------------------------------
CARRIAGEWAY_HAZARDS_QUERY = '''
SELECT
    carriageway_hazards,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY carriageway_hazards
ORDER BY n DESC
'''
duckdb.sql(CARRIAGEWAY_HAZARDS_QUERY).df()

# Define the label mapping
# label_carriageway_hazards = {
#    0: "None",
#    11: "Defective traffic signals",
#    12: "Permanent road signing or markings defective or obscured or inadequate",
#    13: "Roadworks",               
#    14: "Oil or diesel",
#    15: "Mud",
#    16: "Dislodged vehicle load in carriageway",
#    17: "Other object in carriageway",
#    18: "Involvement with previous collision",
#    19: "Pedestrian in carriageway - not injured",
#    20: "Any animal in carriageway (except ridden horse)",
#    21: "Poor or defective road surface",
#    99: "unknown (self reported)",
#    -1: "Data missing or out of range"
# }  
# Aggregation query for carriageway_hazards
CARRIAGEWAY_HAZARDS_AGG_QUERY = '''
SELECT
    CASE    
        WHEN carriageway_hazards = 0 THEN 'None'
        WHEN carriageway_hazards = 11 THEN 'Defective traffic signals'
        WHEN carriageway_hazards = 12 THEN 'Permanent road signing or markings defective or obscured or inadequate'
        WHEN carriageway_hazards = 13 THEN 'Roadworks'               
        WHEN carriageway_hazards = 14 THEN 'Oil or diesel'
        WHEN carriageway_hazards = 15 THEN 'Mud'
        WHEN carriageway_hazards = 16 THEN 'Dislodged vehicle load in carriageway'
        WHEN carriageway_hazards = 17 THEN 'Other object in carriageway'
        WHEN carriageway_hazards = 18 THEN 'Involvement with previous collision'
        WHEN carriageway_hazards = 19 THEN 'Pedestrian in carriageway - not injured'
        WHEN carriageway_hazards = 20 THEN 'Any animal in carriageway (except ridden horse)'
        WHEN carriageway_hazards = 21 THEN 'Poor or defective road surface'
        WHEN carriageway_hazards = 99 THEN 'unknown (self reported)'
        ELSE 'Data missing or out of range'
    END AS carriageway_hazards_group,   
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2
) AS pct
FROM collisions_v
GROUP BY carriageway_hazards_group
ORDER BY n DESC
'''
# Execute and get DF
df_carriageway_hazards = duckdb.sql(CARRIAGEWAY_HAZARDS_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_carriageway_hazards, 'n', 'carriageway_hazards_group')

# ------------------------------
# explore urban_or_rural_area
# ------------------------------
URBAN_OR_RURAL_AREA_QUERY = '''
SELECT
    urban_or_rural_area,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY urban_or_rural_area
ORDER BY n DESC
'''
duckdb.sql(URBAN_OR_RURAL_AREA_QUERY).df()


# Define the label mapping
# label_urban_or_rural_area = {
#    1: "Urban",
#    2: "Rural",
#    3: "Unallocated",
#    -1: "Data missing or out of range"
# }

# Aggregation query for urban_or_rural_area
URBAN_OR_RURAL_AREA_AGG_QUERY = '''
SELECT
    CASE        
        WHEN urban_or_rural_area = 1 THEN 'Urban'
        WHEN urban_or_rural_area = 2 THEN 'Rural'        
        WHEN urban_or_rural_area = 3 THEN 'Unallocated'      
        ELSE 'Data missing or out of range'
    END AS urban_or_rural_area_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2
) AS pct
FROM collisions_v
GROUP BY urban_or_rural_area_group
ORDER BY n DESC
'''
# Execute and get DF
df_urban_or_rural_area = duckdb.sql(URBAN_OR_RURAL_AREA_AGG_QUERY).df()
# Plotting
plot_utils.plot_variable_distribution_old(df_urban_or_rural_area, 'n', 'urban_or_rural_area_group')


# ------------------------------
# explore did_police_officer_attend_scene_of_accident
# ------------------------------
DID_POLICE_OFFICER_ATTEND_SCENE_OF_ACCIDENT_QUERY = '''
SELECT
    did_police_officer_attend_scene_of_accident,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY did_police_officer_attend_scene_of_accident
ORDER BY n DESC
'''
duckdb.sql(DID_POLICE_OFFICER_ATTEND_SCENE_OF_ACCIDENT_QUERY).df()

# Define the label mapping
# label_did_police_officer_attend_scene_of_accident = {
#    1: "Yes",
#    2: "No",        
#    3: "No - accident was reported using a self completion  form (self rep only)",      
#    -1: "Data missing or out of range"
# }  

# Aggregation query for did_police_officer_attend_scene_of_accident
DID_POLICE_OFFICER_ATTEND_SCENE_OF_ACCIDENT_AGG_QUERY = '''
SELECT
    CASE    
        WHEN did_police_officer_attend_scene_of_accident = 1 THEN 'Yes'
        WHEN did_police_officer_attend_scene_of_accident = 2 THEN 'No'
        WHEN did_police_officer_attend_scene_of_accident = 3 THEN 'No - accident was reported using a self completion  form (self rep only)'      
        ELSE 'Data missing or out of range'
    END AS did_police_officer_attend_scene_of_accident_group,       
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2

) AS pct
FROM collisions_v
GROUP BY did_police_officer_attend_scene_of_accident_group
ORDER BY n DESC
'''
# Execute and get DF
df_did_police_officer_attend_scene_of_accident = (
    duckdb.sql(DID_POLICE_OFFICER_ATTEND_SCENE_OF_ACCIDENT_AGG_QUERY).df()
)                                            
# Plotting
plot_utils.plot_variable_distribution_old(
    df_did_police_officer_attend_scene_of_accident, 
    'n', 
    'did_police_officer_attend_scene_of_accident_group'
)


# ------------------------------
# explore trunk_road_flag
# ------------------------------ 

TRUNK_ROAD_FLAG_QUERY = '''
SELECT
    trunk_road_flag,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY trunk_road_flag        
ORDER BY n DESC
'''
duckdb.sql(TRUNK_ROAD_FLAG_QUERY).df()


# Define the label mapping
# label_trunk_road_flag = {
#    1: "Trunk (Roads managed by Highways England)",
#    2: "Non-trunk",
#    -1: "Data missing or out of range"
# }

# Aggregation query for trunk_road_flag
TRUNK_ROAD_FLAG_AGG_QUERY = '''
SELECT

    CASE        
        WHEN trunk_road_flag = 1 THEN 'Trunk (Roads managed by Highways England)'
        WHEN trunk_road_flag = 2 THEN 'Non-trunk'
        ELSE 'Data missing or out of range'
    END AS trunk_road_flag_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY trunk_road_flag_group      
ORDER BY n DESC
'''
# Execute and get DF
df_trunk_road_flag = duckdb.sql(TRUNK_ROAD_FLAG_AGG_QUERY).df() 
# Plotting
plot_utils.plot_variable_distribution_old(df_trunk_road_flag, 
                           'n', 
                           'trunk_road_flag_group')


# ------------------------------
# explore enhanced_severity_collision
# ------------------------------ 
ENHANCED_SEVERITY_COLLISION_QUERY = '''
SELECT
    enhanced_severity_collision,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY enhanced_severity_collision
'''

duckdb.sql(ENHANCED_SEVERITY_COLLISION_QUERY).df()

# Aggregation query for enhanced_severity_collision
ENHANCED_SEVERITY_COLLISION_AGG_QUERY = '''
SELECT
    CASE
        WHEN enhanced_severity_collision = 1 THEN 'Fatal'        
        WHEN enhanced_severity_collision = 5 THEN 'Very Serious'
        WHEN enhanced_severity_collision = 6 THEN 'Moderately Serious'
        WHEN enhanced_severity_collision = 7 THEN 'Less Serious'
        WHEN enhanced_severity_collision = 3 THEN 'Slight'
        ELSE 'Data missing or out of range'
    END AS enhanced_severity_collision_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2
) AS pct
FROM collisions_v
GROUP BY enhanced_severity_collision_group
ORDER BY n DESC
'''
# Execute and get DF
df_enhanced_severity_collision = duckdb.sql(ENHANCED_SEVERITY_COLLISION_AGG_QUERY).df() 
# Plotting
plot_utils.plot_variable_distribution_old(df_enhanced_severity_collision, 
                            'n', 
                            'enhanced_severity_collision_group')


# ------------------------------
# explore collision_injury_based
# ------------------------------ 
COLLISION_INJURY_BASED_QUERY = '''
SELECT
    collision_injury_based,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY collision_injury_based 
'''

duckdb.sql(COLLISION_INJURY_BASED_QUERY).df()



# ------------------------------
# explore collision_adjusted_severity_serious
# ------------------------------
COLLISION_ADJUSTED_SEVERITY_SERIOUS_QUERY = '''
SELECT
    collision_adjusted_severity_serious,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY collision_adjusted_severity_serious
'''
duckdb.sql(COLLISION_ADJUSTED_SEVERITY_SERIOUS_QUERY).df()


# ------------------------------
# explore collision_adjusted_severity_slight
# ------------------------------
COLLISION_ADJUSTED_SEVERITY_SLIGHT_QUERY = '''
SELECT
    collision_adjusted_severity_slight,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY collision_adjusted_severity_slight
'''
duckdb.sql(COLLISION_ADJUSTED_SEVERITY_SLIGHT_QUERY).df()


# ------------------------------
# explore lsoa_of_accident_location
# ------------------------------   

LSOA_OF_ACCIDENT_LOCATION_QUERY = '''
SELECT
    lsoa_of_accident_location,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM collisions_v
GROUP BY lsoa_of_accident_location
'''

duckdb.sql(LSOA_OF_ACCIDENT_LOCATION_QUERY).df()
