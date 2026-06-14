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
path_vehicles = DATA_RAW_DIR / 'vehicles.csv'
# path_casualties = DATA_RAW_DIR / 'casualties.csv'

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
# Create filtered views of vehicles and collisions
# ------------------------------
duckdb.sql(f'''
    CREATE OR REPLACE VIEW vehicles_v AS
    SELECT
        v.*
    FROM '{path_vehicles}' v
    INNER JOIN collisions_v c USING (collision_index);
''')

# ------------------------------
# Exploration of vehicle_type
# ------------------------------
VEHICLE_TYPE_QUERY = '''
SELECT
    vehicle_type,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY vehicle_type
ORDER BY n DESC
'''
df_vehicle_type = duckdb.sql(VEHICLE_TYPE_QUERY).df()


# Define the label mapping
# label_vehicle_type = {
#    1: "Pedal cycle",
#    2: "Motorcycle 50cc and under",
#    3: "Motorcycle 125cc and under",
#    4: "Motorcycle over 125cc and up to 500cc",
#    5: "Motorcycle over 500cc",
#    6: "Taxi/Private hire car",
#    8: "Taxi/Private hire car",
#    9: "Car",
#   10: "Minibus (8 - 16 passenger seats)",
#    11: "Bus or coach (17 or more pass seats)",
#    16: "Ridden horse",
#    17: "Agricultural vehicle",
#    18: "Tram",
#    19: "Van / Goods 3.5 tonnes mgw or under",
#    20: "Goods over 3.5t. and under 7.5t",
#    21: "Goods 7.5 tonnes mgw and over",
#    22: "Mobility scooter",
#    23: "Electric motorcycle",
#    90: "Other vehicle",
#    97: "Motorcycle - unknown cc",
#    98: "Goods vehicle - unknown weight",
#    99: "Unknown vehicle type (self rep only)",
#    103: "Motorcycle - Scooter (1979-1998)",
#    104: "Motorcycle (1979-1998)",
#    105: "Motorcycle - Combination (1979-1998)",
#    106: "Motorcycle over 125cc (1999-2004)",
#    108: "Taxi (excluding private hire cars) (1979-2004)",
#    109: "Car (including private hire cars) (1979-2004)",
#    110: "Minibus/Motor caravan (1979-1998)",
#    113: "Goods over 3.5 tonnes (1979-1998)",
#    -1: "Data missing or out of range"
# }


# Aggregation query for vehicle_type
VEHICLE_TYPE_AGG_QUERY = '''
SELECT
    CASE
        WHEN vehicle_type IN (1,22) THEN 'cycle_mobility_scooter'
        WHEN vehicle_type IN (2,3,4,5,23,97,103,104,105,106) THEN 'motorcycle'
        WHEN vehicle_type IN (8,9,108,109) THEN 'car'
        WHEN vehicle_type IN (10,11,110) THEN 'bus'
        WHEN vehicle_type IN (19,20,21,98,113) THEN 'goods_vehicle'
        ELSE 'others'
    END AS vehicle_type_group,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_vehicle_type = duckdb.sql(VEHICLE_TYPE_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_vehicle_type,
                            'n',
                            'vehicle_type_group')

# ---------------------------------------------
# Exploration of towing_and_articulation
# ---------------------------------------------
TOWING_AND_ARTICULATION_CODE_QUERY = '''
SELECT
    towing_and_articulation,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY towing_and_articulation
ORDER BY n DESC
'''
duckdb.sql(TOWING_AND_ARTICULATION_CODE_QUERY).df()


# Define the label mapping
# label_towing_and_articulation = {
#    0: "No tow/articulation",
#    1: "Articulated vehicle",
#    2: "Double or multiple trailer",
#    3: "Caravan",
#    4: "Single trailer",
#    5: "Other tow",
#    9: "unknown (self reported)",
#    -1: "Data missing or out of range"
# }


# Aggregation query for towing_and_articulation
TOWING_AND_ARTICULATION_AGG_QUERY = '''
SELECT
    CASE
        WHEN towing_and_articulation= 0 THEN 'no_tow_articulation'
        WHEN towing_and_articulation IN (1,2,4) THEN 'towing_articulated_vehicle'
        WHEN towing_and_articulation IN (3) THEN 'caravan'
        ELSE 'other_tow'
    END AS towing_articulation_type,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_towing_and_articulation = duckdb.sql(TOWING_AND_ARTICULATION_AGG_QUERY).df()

# Plotting
plot_variable_distribution(df_towing_and_articulation,
                            'n',
                            'towing_articulation_type')

# ---------------------------------------------
# Exploration of vehicle_manoeuvre
# ---------------------------------------------
VEHICLE_MANOEUVRE_QUERY = '''
SELECT
    vehicle_manoeuvre,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY vehicle_manoeuvre
ORDER BY n DESC
'''

duckdb.sql(VEHICLE_MANOEUVRE_QUERY).df()

# Define the label mapping
# label_manoeuvre = {
#    1: "Reversing",
#    2: "Parked",
#    3: "Waiting to go ahead",
#    4: "Slowing or stopping",
#    5: "Moving off",
#    6: "U-turn",
#    7: "Turning left",
#    8: "Waiting to turn left",
#    9: "Turning right",
#    10: "Waiting to turn right",
#    11: "Changing lane to left",
#    12: "Changing lane to right",
#    13: "Over taking moving vehicle on its offside",
#    14: "Overtaking stationary vehicle on its offside",
#    15: "Overtaking on nearside (passengers side nearest kerb)",
#    19: "Going ahead",
#    20: "Parking",
#    99: "unknown (self reported)",
#    -1: "Data missing or out of range"
# }

# Aggregation query for vehicle_manoeuvre
VEHICLE_MANOEUVRE_AGG_QUERY = '''
SELECT
    CASE
        WHEN vehicle_manoeuvre= 1 THEN 'reversing'
        WHEN vehicle_manoeuvre= 2 THEN 'parked'
        WHEN vehicle_manoeuvre= 3 THEN 'waiting_to_go_ahead'
        WHEN vehicle_manoeuvre= 4 THEN 'slowing_or_stopping'
        WHEN vehicle_manoeuvre= 5 THEN 'moving_off'
        WHEN vehicle_manoeuvre= 6 THEN 'u_turn'
        WHEN vehicle_manoeuvre= 7 THEN 'turning_left'
        WHEN vehicle_manoeuvre= 8 THEN 'waiting_to_turn_left'
        WHEN vehicle_manoeuvre= 9 THEN 'turning_right'
        WHEN vehicle_manoeuvre= 10 THEN 'waiting_to_turn_right'
        WHEN vehicle_manoeuvre= 11 THEN 'changing_lane_to_left'
        WHEN vehicle_manoeuvre= 12 THEN 'changing_lane_to_right'
        WHEN vehicle_manoeuvre= 13 THEN 'overtaking_moving_vehicle_on_offside'
        WHEN vehicle_manoeuvre= 14 THEN 'overtaking_stationary_vehicle_on_offside'
        WHEN vehicle_manoeuvre= 15 THEN 'overtaking_on_nearside'
        WHEN vehicle_manoeuvre= 19 THEN 'going_ahead'
        WHEN vehicle_manoeuvre= 20 THEN 'parking'
        ELSE 'unknown'
    END AS manoeuvre_type,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_vehicle_manoeuvre = duckdb.sql(VEHICLE_MANOEUVRE_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_vehicle_manoeuvre,
                            'n',
                            'manoeuvre_type')

# ---------------------------------------------
# Exploration of vehicle_direction_from
# ---------------------------------------------
VEHICLE_DIRECTION_FROM_QUERY = '''
SELECT
    vehicle_direction_from,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY vehicle_direction_from
ORDER BY n DESC
'''

duckdb.sql(VEHICLE_DIRECTION_FROM_QUERY).df()

# Define the label mapping
# label_vehicle_direction_from = {
#    0: "Parked",
#    1: "North",
#    2: "North East",
#    3: "East",
#    4: "South East",
#    5: "South",
#    6: "South West",
#    7: "West",
#    8: "North West",
#    9: "unknown (self reported)",
#    -1: "Data missing or out of range"
# } 
# Aggregation query for vehicle_direction_from
VEHICLE_DIRECTION_FROM_AGG_QUERY = '''
SELECT
    CASE
        WHEN vehicle_direction_from= 0 THEN 'parked'
        WHEN vehicle_direction_from= 1 THEN 'north'
        WHEN vehicle_direction_from= 2 THEN 'north_east'
        WHEN vehicle_direction_from= 3 THEN 'east'
        WHEN vehicle_direction_from= 4 THEN 'south_east'
        WHEN vehicle_direction_from= 5 THEN 'south'
        WHEN vehicle_direction_from= 6 THEN 'south_west'
        WHEN vehicle_direction_from= 7 THEN 'west'
        WHEN vehicle_direction_from= 8 THEN 'north_west'
        ELSE 'unknown'   
    END AS direction_from,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_vehicle_direction_from = duckdb.sql(VEHICLE_DIRECTION_FROM_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_vehicle_direction_from,
                            'n',
                            'direction_from')
                            
# ---------------------------------------------
# Exploration of vehicle_direction_to
# ---------------------------------------------
VEHICLE_DIRECTION_TO_QUERY = '''
SELECT
    vehicle_direction_to,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY vehicle_direction_to
ORDER BY n DESC
'''

duckdb.sql(VEHICLE_DIRECTION_TO_QUERY).df()

# Define the label mapping
# label_vehicle_direction_to = {
#    0: "Parked",
#    1: "North",
#    2: "North East",
#    3: "East",
#    4: "South East",
#    5: "South",
#    6: "South West",
#    7: "West",
#    8: "North West",
#    9: "unknown (self reported)",
#    -1: "Data missing or out of range"
# } 
# Aggregation query for vehicle_direction_to
VEHICLE_DIRECTION_TO_AGG_QUERY = '''
SELECT
    CASE
        WHEN vehicle_direction_to= 0 THEN 'parked'
        WHEN vehicle_direction_to= 1 THEN 'north'
        WHEN vehicle_direction_to= 2 THEN 'north_east'
        WHEN vehicle_direction_to= 3 THEN 'east'
        WHEN vehicle_direction_to= 4 THEN 'south_east'
        WHEN vehicle_direction_to= 5 THEN 'south'
        WHEN vehicle_direction_to= 6 THEN 'south_west'
        WHEN vehicle_direction_to= 7 THEN 'west'
        WHEN vehicle_direction_to= 8 THEN 'north_west'
        ELSE 'unknown'   
    END AS direction_to,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_vehicle_direction_to = duckdb.sql(VEHICLE_DIRECTION_TO_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_vehicle_direction_to,
                            'n',
                            'direction_to')

# ---------------------------------------------
# Exploration of vehicle_location_restricted_lane
# ---------------------------------------------
VEHICLE_LOCATION_RESTRICTED_LANE_QUERY = '''
SELECT
    vehicle_location_restricted_lane,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY vehicle_location_restricted_lane
ORDER BY n DESC
'''

duckdb.sql(VEHICLE_LOCATION_RESTRICTED_LANE_QUERY).df()

# Define the label mapping
# label_vehicle_location_restricted_lane = {
#    0: "On main carriageway (not in restricted lane)",
#    1: "Tram or Light rail track",
#    2: "Bus lane or Busway",
#    4: "Cycle lane (on main carriageway)",
#    5: "Cycleway or shared use footway (not part of main carriageway)",
#    6: "Lay-by or hard shoulder",
#    9: "Footway (pavement)",
#    99: "unknown (self reported)",
#    -1: "Data missing or out of range"
# }
# Aggregation query for vehicle_location_restricted_lane
VEHICLE_LOCATION_RESTRICTED_LANE_AGG_QUERY = '''
SELECT
    CASE
        WHEN vehicle_location_restricted_lane= 0 THEN 'main_carriageway'
        WHEN vehicle_location_restricted_lane= 1 THEN 'tram_light_rail_track'
        WHEN vehicle_location_restricted_lane= 2 THEN 'bus_lane_busway'
        WHEN vehicle_location_restricted_lane= 4 THEN 'cycle_lane_on_main_carriageway'
        WHEN vehicle_location_restricted_lane= 5 THEN 'cycleway_shared_use_footway'
        WHEN vehicle_location_restricted_lane= 6 THEN 'lay_by_hard_shoulder'
        WHEN vehicle_location_restricted_lane= 9 THEN 'footway_pavement'
        ELSE 'unknown'
    END AS restricted_lane_location,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_vehicle_location_restricted_lane = duckdb.sql(VEHICLE_LOCATION_RESTRICTED_LANE_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_vehicle_location_restricted_lane,
                            'n',
                            'restricted_lane_location')

# ---------------------------------------------
# Exploration of junction_location
# ---------------------------------------------
JUNCTION_LOCATION_QUERY = '''
SELECT
    junction_location,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY junction_location
ORDER BY n DESC
'''

duckdb.sql(JUNCTION_LOCATION_QUERY).df()

# Define the label mapping
# label_junction_location = {
#    0: "Not at or within 20 metres of junction",
#    1: "Approaching junction or waiting/parked at junction approach",
#    2: "Cleared junction or waiting/parked at junction exit",
#    3: "Leaving roundabout",
#    4: "Entering roundabout",
#    5: "Leaving main road",
#    6: "Entering main road",
#    7: "Entering from slip road",
#    8: "Mid Junction - on roundabout or on main road",
#    9: "unknown (self reported)",
#    -1: "Data missing or out of range"
# }

# Aggregation query for junction_location
JUNCTION_LOCATION_AGG_QUERY = '''
SELECT
    CASE
        WHEN junction_location= 0 THEN 'not_at_junction'
        WHEN junction_location IN (1,2) THEN 'approach_exit'
        WHEN junction_location = 8 THEN 'in_junction'
        WHEN junction_location IN (3,4,5,6,7) THEN 'maneuvering'
        ELSE 'unknown'
    END AS junction_type,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_junction_location = duckdb.sql(JUNCTION_LOCATION_AGG_QUERY).df()

# Plotting
plot_variable_distribution(df_junction_location,
                             'n', 
                             'junction_type')

# ---------------------------------------------
# Exploration of skidding_and_overturning
# ---------------------------------------------
SKIDDING_AND_OVERTURNING_QUERY = '''
SELECT
    skidding_and_overturning,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY skidding_and_overturning
ORDER BY n DESC
'''
df = duckdb.sql(SKIDDING_AND_OVERTURNING_QUERY).df()

# Define the label mapping
# labels_skidding = {
#    0: "None",
#    1: "Skidded",
#    2: "Skidded and overturned",
#    3: "Jackknifed",
#    4: "Jackknifed and overturned",
#    5: "Overturned",
#    9: "Unknown (self reported)",
#    -1: "Missing/Out of range"
# }

# Aggregation query for skidding_and_overturning
SKIDDING_AND_OVERTURNING_AGG_QUERY = '''
SELECT
    CASE
        WHEN skidding_and_overturning= 0 THEN 'none'
        WHEN skidding_and_overturning IN (1,2,3,4,5) THEN 'loss_of_control'
        ELSE 'unknown'
    END AS skidding_type,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_skidding_and_overturning = duckdb.sql(SKIDDING_AND_OVERTURNING_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_skidding_and_overturning, 
                            'n',
                            'skidding_type')

# ------------------------------
# Exploration of hit_object_in_carriageway
# ------------------------------
HIT_OBJECT_IN_QUERY = '''
SELECT
    hit_object_in_carriageway,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY hit_object_in_carriageway
ORDER BY n DESC
'''
duckdb.sql(HIT_OBJECT_IN_QUERY).df()

# Define the label mapping
# labels_hit_object_in = {
#    0: "None",
#    1: "Previous accident",
#    2: "Road works",
#    4: "Parked vehicle",
#    5: "Bridge (roof)",
#    6: "Bridge (side)"
#    7: "Bollard or refuge"
#    8: "Open door of vehicle"
#    9: "Central island of roundabout",
#   10: "Kerb",
#   11: "Other object",
#   12: "Any animal (except ridden horse)",
#   99: "unknown (self reported)",
#   -1: "Missing/Out of range"
# }

# Aggregation query for hit_object_in_carriageway
HIT_OBJECT_INAGG_QUERY = '''
SELECT
    CASE
        WHEN hit_object_in_carriageway= 0 THEN 'None'
        WHEN hit_object_in_carriageway= 1 THEN 'Previous accident'
        WHEN hit_object_in_carriageway= 2 THEN 'Road works'
        WHEN hit_object_in_carriageway IN (4,8) THEN 'Parked vehicle or door opened'
        WHEN hit_object_in_carriageway IN (5,6) THEN 'Bridge'
        WHEN hit_object_in_carriageway IN (7,9,10) THEN 'Kerb, Bollard, refuge or central island'
        WHEN hit_object_in_carriageway= 11 THEN 'Other object'     
        WHEN hit_object_in_carriageway= 12 THEN 'Any animal (except ridden horse)'
        WHEN hit_object_in_carriageway= 99 THEN 'Unknown (self reported)'
        ELSE 'Missing or out of range'
    END AS hit_object_in_carriageway,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_hit_object_in_carriageway = duckdb.sql(HIT_OBJECT_INAGG_QUERY).df()
# Plotting
plot_variable_distribution(df_hit_object_in_carriageway, 
                            'n',
                            'hit_object_in_carriageway')


# ------------------------------
# Exploration of vehicle_leaving_carriageway
# ------------------------------
VEHICLE_LEAVING_CARRIAGEWAY_QUERY = '''
SELECT
    vehicle_leaving_carriageway,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY vehicle_leaving_carriageway
ORDER BY n DESC
'''
duckdb.sql(VEHICLE_LEAVING_CARRIAGEWAY_QUERY).df()

# Define the label mapping
# label_vehicle_leaving_carriageway = {
#    0: "Did not leave carriageway",
#    1: "Nearside",
#    2: "Nearside and rebounded",
#    3: "Straight ahead at junction",
#    4: "Offside on to central reservation",
#    5: "Offside on to centrl res + rebounded",
#    6: "Offside - crossed central reservation",
#    7: "Offside",
#    8: "Offside and rebounded",
#    9: "unknown (self reported)",
#    -1: "Data missing or out of range"
# }

# Aggregation query for vehicle_leaving_carriageway
VEHICLE_LEAVING_CARRIAGEWAY_AGG_QUERY = '''
SELECT
    CASE
        WHEN vehicle_leaving_carriageway= 0 THEN 'did_not_leave_carriageway'
        WHEN vehicle_leaving_carriageway IN (1,2) THEN 'nearside'
        WHEN vehicle_leaving_carriageway= 3 THEN 'straight_ahead_at_junction'
        WHEN vehicle_leaving_carriageway IN (4,5,6,7,8) THEN 'offside'
        ELSE 'unknown'
    END AS leaving_carriageway_type,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_vehicle_leaving_carriageway = duckdb.sql(VEHICLE_LEAVING_CARRIAGEWAY_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_vehicle_leaving_carriageway,
                            'n',
                            'leaving_carriageway_type') 


# ------------------------------
# Exploration of hit_object_off_carriageway
# ------------------------------
HIT_OBJECT_OFF_QUERY = '''
SELECT
    hit_object_off_carriageway,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY hit_object_off_carriageway
ORDER BY n DESC
'''
duckdb.sql(HIT_OBJECT_OFF_QUERY).df()



# Define the label mapping
# labels_hit_object_off = {
#    0: "None",
#    1: "Road sign or traffic signal",
#    2: "Lamp post",
#    3: "Telegraph or electricity pole",
#    4: "Tree",
#    5: "Bus stop or bus shelter",
#    6: "Central crash barrier",
#    7: "Near/Offside crash barrier"
#    8: "Submerged in water"
#    9: "Entered ditch",
#   10: "Other permanent object",
#   11: "Wall or fence",
#   99: "unknown (self reported)",
#   -1: "Missing/Out of range"
# }

# Aggregation query for hit_object_off_carriageway
HIT_OBJECT_OFF_AGG_QUERY = '''
SELECT
    CASE
        WHEN hit_object_off_carriageway= 0 THEN 'None'
        WHEN hit_object_off_carriageway= 1 THEN 'Road sign or traffic signal'
        WHEN hit_object_off_carriageway= 2 THEN 'Lamp post'
        WHEN hit_object_off_carriageway= 3 THEN 'Telegraph or electricity pole'
        WHEN hit_object_off_carriageway= 4 THEN 'Tree'
        WHEN hit_object_off_carriageway= 5 THEN 'Bus stop or bus shelter'
        WHEN hit_object_off_carriageway= 6 THEN 'Central crash barrier'
        WHEN hit_object_off_carriageway= 7 THEN 'Near/Offside crash barrier'
        WHEN hit_object_off_carriageway= 8 THEN 'Submerged in water'
        WHEN hit_object_off_carriageway= 9 THEN 'Entered ditch'
        WHEN hit_object_off_carriageway= 10 THEN 'Other permanent object'
        WHEN hit_object_off_carriageway= 11 THEN 'Wall or fence'
        WHEN hit_object_off_carriageway= 99 THEN 'Unknown (self reported)'
        ELSE 'Missing or out of range'
    END AS hit_object_off_carriageway,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_hit_object_off_carriageway = duckdb.sql(HIT_OBJECT_OFF_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_hit_object_off_carriageway, 
                            'n',
                            'hit_object_off_carriageway') 

# ------------------------------
# Exploration of first_point_of_impact
# ------------------------------
FIRST_POINT_OF_IMPACT_QUERY = '''
SELECT
    first_point_of_impact,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY first_point_of_impact
ORDER BY n DESC
'''
duckdb.sql(FIRST_POINT_OF_IMPACT_QUERY).df()


# Define the label mapping
# labels_first_point_of_impact = {
#    0: "Did not impact",
#    1: "Front",
#    2: "Back",
#    3: "Offside",
#    4: "Nearside",
#    9: "unknown (self reported)",
#    -1: "Data missing or out of range"
# }

# Aggregation query for first_point_of_impact
FIRST_POINT_OF_IMPACT_AGG_QUERY = '''
SELECT
    CASE
        WHEN first_point_of_impact= 0 THEN 'did_not_impact'
        WHEN first_point_of_impact= 1 THEN 'front'
        WHEN first_point_of_impact= 2 THEN 'back'
        WHEN first_point_of_impact= 3 THEN 'offside'
        WHEN first_point_of_impact= 4 THEN 'nearside'
        ELSE 'unknown'
    END AS point_of_impact,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_first_point_of_impact = duckdb.sql(FIRST_POINT_OF_IMPACT_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_first_point_of_impact,
                            'n',
                            'point_of_impact')  


# ------------------------------
# Exploration of vehicle_left_hand_drive
# ------------------------------
VEHICLE_LEFT_HAND_DRIVE_QUERY = '''
SELECT
    vehicle_left_hand_drive,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY vehicle_left_hand_drive
ORDER BY n DESC
'''

duckdb.sql(VEHICLE_LEFT_HAND_DRIVE_QUERY).df()

# Define the label mapping
# label_vehicle_left_hand_drive = {
#    1: "No",
#    2: "Yes",
#    9: "Unknown",
#    -1: "Data missing or out of range"
# }

# Aggregation query for vehicle_left_hand_drive
VEHICLE_LEFT_HAND_DRIVE_AGG_QUERY = '''
SELECT

    CASE
        WHEN vehicle_left_hand_drive= 1 THEN 'No'
        WHEN vehicle_left_hand_drive= 2 THEN 'Yes'
        ELSE 'Unknown'
    END AS left_hand_drive,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2 ) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_vehicle_left_hand_drive = duckdb.sql(VEHICLE_LEFT_HAND_DRIVE_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_vehicle_left_hand_drive,
                            'n',
                            'left_hand_drive')

# ------------------------------
# Exploration of journey_purpose_of_driver
# ------------------------------
JOURNEY_DRIVER_QUERY = '''
SELECT
    journey_purpose_of_driver,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY journey_purpose_of_driver
ORDER BY n DESC
'''

duckdb.sql(JOURNEY_DRIVER_QUERY).df()

# Define the label mapping
# label_journey_purpose_of_driver = {
#    1: "Journey as part of work",
#    2: "Commuting to or from work",
#    6: "Not known or not requested",
#    7: "Education and educational escort",
#    8: "Emergency vehicle (blue light) on response",
#    9: "Personal business or leisure",
#    -1: "Data missing or out of range"
# } 

# Aggregation query for journey_purpose_of_driver
JOURNEY_DRIVER_AGG_QUERY = '''
SELECT
    CASE
        WHEN journey_purpose_of_driver= 1 THEN 'work'
        WHEN journey_purpose_of_driver= 2 THEN 'commuting'
        WHEN journey_purpose_of_driver= 7 THEN 'education_escort'
        WHEN journey_purpose_of_driver= 8 THEN 'emergency_vehicle'
        WHEN journey_purpose_of_driver= 9 THEN 'personal_business_leisure'
        ELSE 'not_known_not_requested'
    END AS journey_purpose,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_journey_purpose_of_driver = duckdb.sql(JOURNEY_DRIVER_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_journey_purpose_of_driver,
                            'n',
                            'journey_purpose')


# ------------------------------
# Exploration of sex_of_driver
# ------------------------------
SEX_OF_DRIVER_QUERY = '''
SELECT
    sex_of_driver,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY sex_of_driver
ORDER BY n DESC
'''

duckdb.sql(SEX_OF_DRIVER_QUERY).df()

# Define the label mapping
# label_sex_of_driver = {
#    1: "Male",
#    2: "Female",
#    3: "Not known",
#    -1: "Data missing or out of range"
# }
# Aggregation query for sex_of_driver
SEX_OF_DRIVER_AGG_QUERY = '''
SELECT
    CASE
        WHEN sex_of_driver= 1 THEN 'Male'
        WHEN sex_of_driver= 2 THEN 'Female'
        ELSE 'Not known'
    END AS sex_of_driver,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_sex_of_driver = duckdb.sql(SEX_OF_DRIVER_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_sex_of_driver,
                            'n',
                            'sex_of_driver')

# ------------------------------
# Exploration of age_band_of_driver
# ------------------------------
AGE_BAND_OF_DRIVER_QUERY = '''
SELECT
    age_band_of_driver,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY age_band_of_driver
ORDER BY n DESC
'''

duckdb.sql(AGE_BAND_OF_DRIVER_QUERY).df()

# Define the label mapping
# label_age_band_of_driver = {
#     1: "0-5",
#     2: "6-10",
#     3: "11-15",
#     4: "16-20",
#     5: "21-25",
#     6: "26-35",
#     7: "36-45",
#     8: "46-55",
#     9: "56-60",
#     10: "66-75",  
#     11: "Over 75",
#     -1: "Missing or out of range"
# }

# Aggregation query for age_band_of_driver
AGE_BAND_OF_DRIVER_AGG_QUERY = '''
SELECT
    CASE
        WHEN age_band_of_driver= 1 THEN '0-5'
        WHEN age_band_of_driver= 2 THEN '6-10'
        WHEN age_band_of_driver= 3 THEN '11-15'
        WHEN age_band_of_driver= 4 THEN '16-20'
        WHEN age_band_of_driver= 5 THEN '21-25'
        WHEN age_band_of_driver= 6 THEN '26-35'
        WHEN age_band_of_driver= 7 THEN '36-45'     
        WHEN age_band_of_driver= 8 THEN '46-55'
        WHEN age_band_of_driver= 9 THEN '56-60'
        WHEN age_band_of_driver= 10 THEN '66-75'  
        WHEN age_band_of_driver= 11 THEN 'Over 75'
        ELSE 'Missing or out of range'
    END AS age_band_of_driver,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_age_band_of_driver = duckdb.sql(AGE_BAND_OF_DRIVER_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_age_band_of_driver, 
                            'n', 
                            'age_band_of_driver')


# ---------------------------------------------
# Exploration of engine_capacity_cc
# ---------------------------------------------
ENGINE_CAPACITY_QUERY = '''
SELECT
    engine_capacity_cc,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY engine_capacity_cc
ORDER BY n DESC
'''

duckdb.sql(ENGINE_CAPACITY_QUERY).df()

# Aggregation query for engine_capacity_cc
ENGINE_CAPACITY_AGG_QUERY = '''
SELECT 
    -- Agrupación por Tipo de Vehículo
    CASE
        WHEN vehicle_type IN (1,22) THEN 'cycle_mobility_scooter'
        WHEN vehicle_type IN (2,3,4,5,23,97,103,104,105,106) THEN 'motorcycle'
        WHEN vehicle_type IN (8,9,108,109) THEN 'car'
        WHEN vehicle_type IN (10,11,110) THEN 'bus'
        WHEN vehicle_type IN (19,20,21,98,113) THEN 'goods_vehicle'
        ELSE 'others'
    END AS vehicle_group,

    -- Agrupación por Propulsión
    CASE
        WHEN propulsion_code IN (3,10,11,12) THEN 'Electric'
        WHEN propulsion_code IN (8) THEN 'Hybrid'
        WHEN propulsion_code IN (1,2,5,6,7,9) THEN 'ICE'
        ELSE 'Unknown'
    END AS propulsion_type,

    -- Agrupación por Cilindrada (Engine CC)
    CASE 
        WHEN engine_capacity_cc <= 0 OR engine_capacity_cc IS NULL THEN '0 (Electric/Unknown)'
        WHEN engine_capacity_cc <= 125 THEN 'Ultra-light (0-125cc)'
        WHEN engine_capacity_cc <= 600 THEN 'Light (126-600cc)'
        WHEN engine_capacity_cc <= 1600 THEN 'Medium (601-1600cc)'
        WHEN engine_capacity_cc <= 3500 THEN 'Large (1601-3500cc)'
        WHEN engine_capacity_cc <= 12000 THEN 'Heavy Duty (3501-12000cc)'
        ELSE 'Special/Over-size (>12000cc)'
    END AS engine_cc_group,

    -- Estadísticas
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct,
    AVG(engine_capacity_cc) FILTER (WHERE engine_capacity_cc > 0) AS avg_cc_in_group
FROM vehicles_v
GROUP BY 1, 2, 3
ORDER BY vehicle_group, n DESC
'''

duckdb.sql(ENGINE_CAPACITY_AGG_QUERY).df()

# ---------------------------------------------
# Exploration of propulsion_type
# ---------------------------------------------
PROPULSION_CODE_QUERY = '''
SELECT
    propulsion_code,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY propulsion_code
ORDER BY n DESC
'''

duckdb.sql(PROPULSION_CODE_QUERY).df()

# Define the label mapping
# label_propulsion_code = {
#    1: "Petrol",
#    2: "Heavy oil",
#    3: "Electric",
#    4: "Steam",
#    5: "Gas",
#    6: "Petrol/Gas (LPG)",
#    7: "Gas/Bi-fuel",
#    8: "Hybrid electric",
#    9: "Gas Diesel",
#    10: "New fuel technology",
#    11: "Fuel cells",
#    12: "Electric diesel",
#    -1: "Undefined"
# }

# Aggregation query for propulsion types
PROPULSION_AGG_QUERY = '''
SELECT
    CASE
        WHEN propulsion_code IN (3,10,11,12) THEN 'Electric'
        WHEN propulsion_code IN (8) THEN 'Hybrid'
        WHEN propulsion_code IN (1,2,5,6,7,9) THEN 'ICE'
        ELSE 'Unknown'
    END AS propulsion_type,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''

# Execute and get DF
df_propulsion = duckdb.sql(PROPULSION_AGG_QUERY).df()

# Plotting
plot_variable_distribution(df_propulsion,
                            'n',
                            'propulsion_type')

# ---------------------------------------------
# Exploration of escooter_flag
# ---------------------------------------------
ESCOOTER_FLAG_QUERY = '''
SELECT
    escooter_flag,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY escooter_flag
ORDER BY n DESC
'''

duckdb.sql(ESCOOTER_FLAG_QUERY).df()

# define the label mapping
# label_escooter_flag = {
#    1: "Vehicle was an e-scooter",
#    0: "Vehicle was not an e-scooter"
# } 

# Aggregation query for escooter_flag
ESCOOTER_FLAG_AGG_QUERY = '''
SELECT
    CASE
        WHEN escooter_flag= 1 THEN 'e_scooter'
        WHEN escooter_flag= 0 THEN 'not_e_scooter'
        ELSE 'unknown'
    END AS escooter_status,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vehicles_v
GROUP BY 1
ORDER BY n DESC
'''
# Execute and get DF
df_escooter_flag = duckdb.sql(ESCOOTER_FLAG_AGG_QUERY).df()
# Plotting
plot_variable_distribution(df_escooter_flag,
                            'n',
                            'escooter_status')