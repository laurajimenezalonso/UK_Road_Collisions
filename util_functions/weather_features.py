import pandas as pd

def enrich_weather_features(uk_daily, collisions, severity_filter=None):
    '''
    Adds weather-based collision features to the daily dataframe.
    
    Parameters
    ----------
    uk_daily : pd.DataFrame
        Daily aggregated dataframe indexed by date.
    collisions : pd.DataFrame
        Raw collisions dataframe with weather_conditions and date.
    
    Returns
    -------
    pd.DataFrame
        uk_daily enriched with weather condition features.
    '''

    # Map original weather codes to grouped categories
    weather_map = {
        1: 'Clear',
        2: 'Rain',
        3: 'Snow',
        4: 'Clear',
        5: 'Rain',
        6: 'Snow',
        7: 'Fog',
        8: 'Other_unknown',
        9: 'Other_unknown',
        -1: 'Other_unknown'
    }

    collisions = collisions.copy()
    collisions['weather_grouped'] = collisions['weather_conditions'].map(weather_map)

    # Apply severity filter if needed
    if severity_filter is not None:
        collisions = collisions[collisions['collision_severity'] == severity_filter]

    # Count collisions per day per weather category
    weather_daily = (
        collisions
        .groupby(['date', 'weather_grouped'])
        .size()
        .reset_index(name='n')
        .pivot(index='date', columns='weather_grouped', values='n')
        .fillna(0)
    )

    # Prefix for clarity
    prefix = (
        f"n_fatal_" if severity_filter == 1 else
        f"n_serious_" if severity_filter == 2 else
        f"n_slight_" if severity_filter == 3 else
        "n_collision_"
    )

    weather_daily = weather_daily.add_prefix(prefix)

    # Merge with uk_daily
    uk_daily = uk_daily.merge(weather_daily, left_index=True, right_index=True, how='left')
    uk_daily = uk_daily.fillna(0)

    return uk_daily



def create_lagged_weather_features(df, weather_cols, lags=[1, 7, 14]):
    """
    Create lagged versions of weather-related collision count columns.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with datetime index.
    weather_cols : list
        List of column names to lag.
    lags : list
        List of integers representing lag periods (in days).
    
    Returns
    -------
    pd.DataFrame
        DataFrame with new lagged features added.
    """
    
    df = df.copy()
    
    for col in weather_cols:
        for lag in lags:
            lag_col = f"{col}_lag{lag}"
            df[lag_col] = df[col].shift(lag)
    
    return df
