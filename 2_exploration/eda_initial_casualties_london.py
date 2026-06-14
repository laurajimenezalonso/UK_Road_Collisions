from pathlib import Path
import sys

# Ensure repo root is on sys.path so `util_functions` can be imported
# This uses the script's location to compute the repo root (parent of the parent)
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import duckdb
from util_functions.plotting_functions import plot_variable_distribution


# ------------------------------
# Parameters and paths
# ------------------------------
# Define data directories
DATA_RAW_DIR = Path('../0_data_raw/accidents')
DATA_CLEAN_DIR = Path('../1_data_clean')

# Define file paths
path_collisions = DATA_RAW_DIR / 'collisions.csv'
# path_vehicles = DATA_RAW_DIR / 'vehicles.csv'
path_casualties = DATA_RAW_DIR / 'casualties.csv'

# Years to include
YEAR_MIN = 2018
YEAR_MAX = 2024  # inclusive

# ONS codes for London districts (E09000001–E09000033)
london_districts = [
    f'E090000{i:02d}' for i in range(1, 34)
]
LONDON_DISTRICTS_SQL = "'" + "', '".join(london_districts) + "'"

# Output path for the aggregated dataset
OUTPUT_PATH = DATA_CLEAN_DIR / f'collisions_london_{YEAR_MIN}_{YEAR_MAX}_agg.parquet'

# Create clean data directory if it doesn't exist
DATA_CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------
# Create filtered views of collisions
# ------------------------------
duckdb.sql(f'''
    CREATE OR REPLACE VIEW collisions_v AS
    SELECT c.*
    FROM '{path_collisions}' AS c
    WHERE
        local_authority_ons_district IN ({LONDON_DISTRICTS_SQL})
        AND collision_year >= {YEAR_MIN}
        AND collision_year <= {YEAR_MAX};
''')

# ------------------------------
# Create filtered views of casualties and collisions
# ------------------------------
duckdb.sql(f'''
    CREATE OR REPLACE VIEW casualties_v AS
    SELECT
        cas.*
    FROM '{path_casualties}' cas
    INNER JOIN collisions_v c USING (collision_index);
''')

# ------------------------------
# Exploration of casualty_class
# ------------------------------
CASUALTY_CLASS_QUERY = '''
SELECT
    casualty_class,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY casualty_class
ORDER BY n DESC
'''
duckdb.sql(CASUALTY_CLASS_QUERY).df()

# Define the label mapping
# label_casualty_class = {
#    1: "Driver or rider",
#    2: "Passenger",
#    3: "Pedestrian",
# }

# Aggregation query for casualty_class
CASUALTY_CLASS_AGG_QUERY = '''
SELECT
    CASE
        WHEN casualty_class = 1 THEN 'driver_or_rider'
        WHEN casualty_class = 2 THEN 'passenger'
        WHEN casualty_class = 3 THEN 'pedestrian'
        ELSE 'others'
    END AS casualty_class_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_casualty_class = duckdb.sql(CASUALTY_CLASS_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_casualty_class,
                           'n',
                           'casualty_class_group')


# ------------------------------
# Exploration of sex_of_casualty
# ------------------------------
SEX_OF_CASUALTY_QUERY = '''
SELECT
    sex_of_casualty,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY sex_of_casualty
ORDER BY n DESC
'''
duckdb.sql(SEX_OF_CASUALTY_QUERY).df()

# Define the label mapping
# label_sex_of_casualty = {
#    1: "Male",
#    2: "Female",
#    3: "Data missing or out of range",
# }
# Aggregation query for sex_of_casualty
SEX_OF_CASUALTY_AGG_QUERY = '''
SELECT
    CASE
        WHEN sex_of_casualty = 1 THEN 'male'
        WHEN sex_of_casualty = 2 THEN 'female'
        ELSE 'unknown'
    END AS sex_of_casualty_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2   ) AS pct
FROM casualties_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_sex_of_casualty = duckdb.sql(SEX_OF_CASUALTY_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_sex_of_casualty,
                           'n',
                           'sex_of_casualty_group')


# ------------------------------
# Exploration of age_band_of_casualty
# ------------------------------
AGE_BAND_OF_CASUALTY_QUERY = '''
SELECT
    age_band_of_casualty,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY age_band_of_casualty
ORDER BY n DESC
'''
duckdb.sql(AGE_BAND_OF_CASUALTY_QUERY).df()

# Define the label mapping
# label_age_band_of_casualty = {
#    1: "0 - 5",
#    2: "6 - 10",
#    3: "11 - 15",
#    4: "16 - 20",
#    5: "21 - 25",
#    6: "26 - 35",
#    7: "36 - 45",
#    8: "46 - 55",
#    9: "56 - 65",
#    10: "66 - 75",
#    11: "Over 75",
#    -1: "Data missing or out of range",
# }
# Aggregation query for age_band_of_casualty
AGE_BAND_OF_CASUALTY_AGG_QUERY = '''
SELECT
    CASE
        WHEN age_band_of_casualty = 1 THEN '0-5'
        WHEN age_band_of_casualty = 2 THEN '6-10'
        WHEN age_band_of_casualty = 3 THEN '11-15'
        WHEN age_band_of_casualty = 4 THEN '16-20'
        WHEN age_band_of_casualty = 5 THEN '21-25'
        WHEN age_band_of_casualty = 6 THEN '26-35'
        WHEN age_band_of_casualty = 7 THEN '36-45'
        WHEN age_band_of_casualty = 8 THEN '46-55'
        WHEN age_band_of_casualty = 9 THEN '56-65'
        WHEN age_band_of_casualty = 10 THEN '66-75'
        WHEN age_band_of_casualty = 11 THEN 'over_75'
        ELSE 'unknown'
    END AS age_band_of_casualty_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2   ) AS pct
FROM casualties_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_age_band_of_casualty = duckdb.sql(AGE_BAND_OF_CASUALTY_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_age_band_of_casualty,
                           'n',
                           'age_band_of_casualty_group')

# ------------------------------
# Exploration of casualty_severity
# ------------------------------
CASUALTY_SEVERITY_QUERY = '''
SELECT
    casualty_severity,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY casualty_severity
ORDER BY n DESC
'''
duckdb.sql(CASUALTY_SEVERITY_QUERY).df()

# define the label mapping
# label_casualty_severity = {
#    1: "Fatal",
#    2: "Serious",
#    3: "Slight",
# }

# Aggregation query for casualty_severity
CASUALTY_SEVERITY_AGG_QUERY = '''
SELECT
    CASE
        WHEN casualty_severity = 1 THEN 'fatal'
        WHEN casualty_severity = 2 THEN 'serious'
        WHEN casualty_severity = 3 THEN 'slight'
        ELSE 'unknown'
    END AS casualty_severity_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_casualty_severity = duckdb.sql(CASUALTY_SEVERITY_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_casualty_severity,
                           'n',
                           'casualty_severity_group')


# ------------------------------
# Exploration of pedestrian_location
# ------------------------------
PEDESTRIAN_LOCATION_QUERY = '''
SELECT
    pedestrian_location,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY pedestrian_location
ORDER BY n DESC
'''
duckdb.sql(PEDESTRIAN_LOCATION_QUERY).df()


# define the label mapping
# label_pedestrian_location = {
#    0: "Not a Pedestrian",
#    1: "Crossing on pedestrian crossing facility",
#    2: "Crossing in zig-zag approach lines",
#    3: "Crossing in zig-zag exit lines",
#    4: "Crossing elsewhere within 50m. of pedestrian crossing",
#    5: "In carriageway, crossing elsewhere",
#    6: "On footway or verge",
#    7: "On refuge, central island or central reservation",
#    8: "In centre of carriageway - not on refuge, island or central reservation",
#    9: "In carriageway, not crossing",
#    10: "Unknown or other",
#    -1: "Data missing or out of range",
# }

# Aggregation query for pedestrian_location
PEDESTRIAN_LOCATION_AGG_QUERY = '''
SELECT
    CASE
        WHEN pedestrian_location = 0 THEN 'not_a_pedestrian'
        WHEN pedestrian_location = 1 THEN 'crossing_on_pedestrian_crossing_facility'
        WHEN pedestrian_location = 2 THEN 'crossing_in_zig_zag_approach_lines'
        WHEN pedestrian_location = 3 THEN 'crossing_in_zig_zag_exit_lines'
        WHEN pedestrian_location = 4 THEN 'crossing_elsewhere_within_50m_of_pedestrian_crossing'
        WHEN pedestrian_location = 5 THEN 'in_carriageway_crossing_elsewhere'
        WHEN pedestrian_location = 6 THEN 'on_footway_or_verge'
        WHEN pedestrian_location = 7 THEN 'on_refuge_central_island_or_central_reservation'
        WHEN pedestrian_location = 8 THEN 'in_centre_of_carriageway_not_on_refuge_island_or_central_reservation'
        WHEN pedestrian_location = 9 THEN 'in_carriageway_not_crossing'
        ELSE 'unknown'
    END AS pedestrian_location_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_pedestrian_location = duckdb.sql(PEDESTRIAN_LOCATION_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_pedestrian_location,
                           'n',
                           'pedestrian_location_group')

# ------------------------------
# Exploration of pedestrian_movement
# ------------------------------
PEDESTRIAN_MOVEMENT_QUERY = '''
SELECT
    pedestrian_movement,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY pedestrian_movement
ORDER BY n DESC
'''
duckdb.sql(PEDESTRIAN_MOVEMENT_QUERY).df()


# define the label mapping
# label_pedestrian_movement = {
#    0: "Not a Pedestrian",
#    1: "Crossing from driver's nearside",
#    2: "Crossing from nearside - masked by parked or stationary vehicle",
#    3: "Crossing from driver's offside",
#    4: "Crossing from offside - masked by  parked or stationary vehicle",
#    5: "In carriageway, stationary - not crossing  (standing or playing)",
#    6: "In carriageway, stationary - not crossing  (standing or playing) - masked by parked or stationary vehicle",
#    7: "Walking along in carriageway, facing traffic",
#    8: "Walking along in carriageway, back to traffic",
#    9: "Unknown or other",
# }
# Aggregation query for pedestrian_movement
PEDESTRIAN_MOVEMENT_AGG_QUERY = '''
SELECT
    CASE
        WHEN pedestrian_movement = 0 THEN 'not_a_pedestrian'
        WHEN pedestrian_movement IN (1,2,3,4) THEN 'crossing_road'
        WHEN pedestrian_movement IN (5,6) THEN 'in_carriageway'
        WHEN pedestrian_movement IN (7,8) THEN 'walking_along_in_carriageway'
        ELSE 'unknown'
    END AS pedestrian_movement_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_pedestrian_movement = duckdb.sql(PEDESTRIAN_MOVEMENT_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_pedestrian_movement,
                           'n',
                           'pedestrian_movement_group')

# ------------------------------
# Exploration of car_passenger
# ------------------------------
CAR_PASSENGER_QUERY = '''
SELECT
    car_passenger,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY car_passenger
ORDER BY n DESC
'''
duckdb.sql(CAR_PASSENGER_QUERY).df()

# define the label mapping
# label_car_passenger = {
#    0: "Not car passenger",
#    1: "Front seat passenger",
#    2: "Rear seat passenger",
#    9: "Unknown (self reported)",
# }
# Aggregation query for car_passenger
CAR_PASSENGER_AGG_QUERY = '''
SELECT
    CASE
        WHEN car_passenger = 0 THEN 'not_car_passenger'
        WHEN car_passenger = 1 THEN 'front_seat_passenger'
        WHEN car_passenger = 2 THEN 'rear_seat_passenger'
        WHEN car_passenger = 9 THEN 'unknown_self_reported'
        ELSE 'unknown'
    END AS car_passenger_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_car_passenger = duckdb.sql(CAR_PASSENGER_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_car_passenger,
                           'n',
                           'car_passenger_group')

# ------------------------------
# Exploration of bus_or_coach_passenger
# ------------------------------
BUS_OR_COACH_PASSENGER_QUERY = '''
SELECT
    bus_or_coach_passenger,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY bus_or_coach_passenger
ORDER BY n DESC
'''
duckdb.sql(BUS_OR_COACH_PASSENGER_QUERY).df()


# define the label mapping
# label_bus_or_coach_passenger = {
#    0: "Not a bus or coach passenger",
#    1: "Boarding",
#    2: "Alighting",
#    3: "Standing passenger",
#    4: "Seated passenger",
#    9: "unknown (self reported)",
# }
# Aggregation query for bus_or_coach_passenger
BUS_OR_COACH_PASSENGER_AGG_QUERY = '''
SELECT
    CASE
        WHEN bus_or_coach_passenger = 0 THEN 'not_bus_or_coach_passenger'
        WHEN bus_or_coach_passenger = 1 THEN 'boarding'
        WHEN bus_or_coach_passenger = 2 THEN 'alighting'
        WHEN bus_or_coach_passenger = 3 THEN 'standing_passenger'
        WHEN bus_or_coach_passenger = 4 THEN 'seated_passenger'
        WHEN bus_or_coach_passenger = 9 THEN 'unknown_self_reported'
        ELSE 'unknown'
    END AS bus_or_coach_passenger_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_bus_or_coach_passenger = duckdb.sql(BUS_OR_COACH_PASSENGER_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_bus_or_coach_passenger,
                           'n',
                           'bus_or_coach_passenger_group')

# ------------------------------
# Exploration of pedestrian_road_maintenance_worker
# ------------------------------
PEDESTRIAN_ROAD_MAINTENANCE_WORKER_QUERY = '''
SELECT
    pedestrian_road_maintenance_worker,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY pedestrian_road_maintenance_worker
ORDER BY n DESC
'''
duckdb.sql(PEDESTRIAN_ROAD_MAINTENANCE_WORKER_QUERY).df()


# define the label mapping
# label_pedestrian_road_maintenance_worker = {
#    0: "No / Not applicable",
#    1: "Yes",
#    2: "Not Known",
#    3: "Probable",
#   -1: "Data missing or out of range",
# }

# Aggregation query for pedestrian_road_maintenance_worker
PEDESTRIAN_ROAD_MAINTENANCE_WORKER_AGG_QUERY = '''
SELECT
    CASE
        WHEN pedestrian_road_maintenance_worker = 0 THEN 'no_not_applicable'
        WHEN pedestrian_road_maintenance_worker = 1 THEN 'yes'
        WHEN pedestrian_road_maintenance_worker = 2 THEN 'not_known'
        WHEN pedestrian_road_maintenance_worker = 3 THEN 'probable'
        ELSE 'unknown'
    END AS pedestrian_road_maintenance_worker_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_pedestrian_road_maintenance_worker = duckdb.sql(PEDESTRIAN_ROAD_MAINTENANCE_WORKER_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_pedestrian_road_maintenance_worker,
                           'n',
                           'pedestrian_road_maintenance_worker_group')

# ------------------------------
# Exploration of casualty_type
# ------------------------------
CASUALTY_TYPE_QUERY = '''
SELECT
    casualty_type,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY casualty_type
ORDER BY n DESC
'''
duckdb.sql(CASUALTY_TYPE_QUERY).df()

# define the label mapping
# label_casualty_type = {
#    0: "Pedestrian",
#    1: "Cyclist",
#    2: "Motorcycle 50cc and under rider or passenger",
#    3: "Motorcycle 125cc and under rider or passenger",
#    4: "Motorcycle over 125cc and up to 500cc rider
#    5: "Motorcycle over 500cc rider or passenger",
#    8: "Taxi/Private hire car occupant",
#    9: "Car occupant",
#    10: "Minibus (8 - 16 passenger seats) occupant",
#    11: "Bus or coach occupant (17 or more pass seats)",
#    16: "Horse rider",
#    17: "Agricultural vehicle occupant",
#    18: "Tram occupant",
#    19: "Van / Goods vehicle (3.5 tonnes mgw or under
#    20: "Goods vehicle (over 3.5t. and under 7.5t.) occupant",
#    21: "Goods vehicle (7.5 tonnes mgw and over) occupant",
#    22: "Mobility scooter rider",
#    23: "Electric motorcycle rider or passenger",
#    90: "Other vehicle occupant",
#    97: "Motorcycle - unknown cc rider or passenger",
#    98: "Goods vehicle (unknown weight) occupant",
#    99: "Unknown vehicle type (self rep only)",
#    103: "Motorcycle - Scooter (1979-1998)",
#    104: "Motorcycle (1979-1998)",
#    105: "Motorcycle - Combination (1979-1998)",
#    106: "Motorcycle over 125cc (1999-2004)",
#    108: "Taxi (excluding private hire cars) (1979-2004)",
#    109: "Car (including private hire cars) (1979-2004)",
#    110: "Minibus/Motor caravan (1979-1998)",
#    113: "Goods over 3.5 tonnes (1979-1998)",
# }


# Aggregation query for casualty_type
CASUALTY_TYPE_AGG_QUERY = '''
SELECT
    CASE
        WHEN casualty_type = 0 THEN 'pedestrian'
        WHEN casualty_type = 1 THEN 'cyclist'
        WHEN casualty_type IN (2,3,4,5,97,103,104,105,106) THEN 'motorcycle_rider_or_passenger'
        WHEN casualty_type IN (8,9,10,11,108,109,110) THEN 'car_or_bus_occupant'
        WHEN casualty_type IN (19,20,21,98,113) THEN 'goods_vehicle_occupant'
        ELSE 'other'
    END AS casualty_type_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_casualty_type = duckdb.sql(CASUALTY_TYPE_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_casualty_type,
                           'n',
                           'casualty_type_group')

# ------------------------------
# Exploration of casualty_imd_decile
# ------------------------------
CASUALTY_IMD_DECILE_QUERY = '''
SELECT
    casualty_imd_decile,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY casualty_imd_decile
ORDER BY n DESC
'''
duckdb.sql(CASUALTY_IMD_DECILE_QUERY).df()


# define the label mapping
# label_casualty_imd_decile = {
#    1: "Most deprived 10%",
#    2: "More deprived 10-20%",
#    3: "More deprived 20-30%",
#    4: "More deprived 30-40%",
#    5: "More deprived 40-50%",
#    6: "Less deprived 40-50%",
#    7: "Less deprived 30-40%",
#    8: "Less deprived 20-30%",
#    9: "Less deprived 10-20%t",
#    10: "Least deprived 10%",
#    11: "Data missing or out of range"
# }

# Aggregation query for casualty_imd_decile
CASUALTY_IMD_DECILE_AGG_QUERY = '''
SELECT
    CASE
        WHEN casualty_imd_decile = 1 THEN 'most_deprived_10pct'
        WHEN casualty_imd_decile = 2 THEN 'more_deprived_10_20pct'
        WHEN casualty_imd_decile = 3 THEN 'more_deprived_20_30pct'
        WHEN casualty_imd_decile = 4 THEN 'more_deprived_30_40pct'
        WHEN casualty_imd_decile = 5 THEN 'more_deprived_40_50pct'
        WHEN casualty_imd_decile = 6 THEN 'less_deprived_40_50pct'
        WHEN casualty_imd_decile = 7 THEN 'less_deprived_30_40pct'
        WHEN casualty_imd_decile = 8 THEN 'less_deprived_20_30pct'
        WHEN casualty_imd_decile = 9 THEN 'less_deprived_10_20pct'
        WHEN casualty_imd_decile = 10 THEN 'least_deprived_10pct'
        ELSE 'unknown'
    END AS casualty_imd_decile_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_casualty_imd_decile = duckdb.sql(CASUALTY_IMD_DECILE_AGG_QUERY).df()
# Plotting 
plot_variable_distribution(df_casualty_imd_decile,
                           'n',
                           'casualty_imd_decile_group')


# ------------------------------
# Exploration of casualty_distance_banding
# ------------------------------
CASUALTY_DISTANCE_BAND_QUERY = '''
SELECT
    casualty_distance_banding,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM casualties_v
GROUP BY casualty_distance_banding
ORDER BY n DESC
'''
duckdb.sql(CASUALTY_DISTANCE_BAND_QUERY).df()