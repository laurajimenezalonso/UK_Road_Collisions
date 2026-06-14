import duckdb
import pandas as pd
from pathlib import Path


def create_collisions_view(path_collisions: Path):
    '''
    Create or replace a DuckDB view for the collisions dataset.
    '''
    duckdb.sql(f'''
        CREATE OR REPLACE VIEW collisions_v AS
        SELECT *
        FROM '{path_collisions}'
    ''')
    return True


def load_daily_collisions(path_collisions: Path) -> pd.DataFrame:
    '''
    Load daily aggregated collision data from the STATS19 collisions table.
    Returns a pandas DataFrame with:
        - date
        - n_collisions
        - n_fatal
        - n_serious
        - n_slight
        - day_of_week
    '''

    # Ensure the view exists
    create_collisions_view(path_collisions)

    query = '''
        SELECT
            date,
            COUNT(*) AS n_collisions,
            EXTRACT(DAYOFWEEK FROM date) AS day_of_week,
            SUM(CASE WHEN collision_severity = 1 THEN 1 ELSE 0 END) AS n_fatal,
            SUM(CASE WHEN collision_severity = 2 THEN 1 ELSE 0 END) AS n_serious,
            SUM(CASE WHEN collision_severity = 3 THEN 1 ELSE 0 END) AS n_slight
        FROM collisions_v
        WHERE date IS NOT NULL
        GROUP BY date
        ORDER BY date
    '''

    df = duckdb.sql(query).df()

    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])

    return df


def load_raw_collisions(path_collisions: Path) -> pd.DataFrame:
    '''
    Load the raw collisions CSV directly into a pandas DataFrame.
    Useful for classification tasks where row-level data is needed.
    '''
    df = pd.read_csv(path_collisions)
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    return df




def load_daily_collisions_by_districts(path_collisions: Path,
                                       district_col: str,
                                       districts: list[str]) -> pd.DataFrame:

    create_collisions_view(path_collisions)

    districts_sql = "'" + "', '".join(districts) + "'"

    query = f"""
        SELECT
            date,
            COUNT(*) AS n_collisions,
            EXTRACT(DAYOFWEEK FROM date) AS day_of_week,
            SUM(CASE WHEN collision_severity = 1 THEN 1 ELSE 0 END) AS n_fatal,
            SUM(CASE WHEN collision_severity = 2 THEN 1 ELSE 0 END) AS n_serious,
            SUM(CASE WHEN collision_severity = 3 THEN 1 ELSE 0 END) AS n_slight
        FROM collisions_v
        WHERE date IS NOT NULL
        AND {district_col} IN ({districts_sql})
        GROUP BY date
        ORDER BY date
    """

    print("DEBUG SQL:\n", query)

    df = duckdb.sql(query).df()
    df["date"] = pd.to_datetime(df["date"])
    return df

