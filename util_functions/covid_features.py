import pandas as pd


def add_lockdown_indicator(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Add a binary indicator for UK COVID lockdown periods.
    '''
    df = df.copy()
    df['covid_lockdown'] = 0

    lockdowns = [
        ('2020-03-23', '2020-07-04'),  # First lockdown
        ('2020-11-05', '2020-12-02'),  # Second lockdown
        ('2021-01-06', '2021-03-29'),  # Third lockdown
    ]

    for start, end in lockdowns:
        mask = (df.index >= pd.to_datetime(start)) & (df.index <= pd.to_datetime(end))
        df.loc[mask, 'covid_lockdown'] = 1

    return df


def add_tier_indicators(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Add binary indicators for UK COVID Tier 1–4 restrictions.
    '''
    df = df.copy()

    tier_periods = {
        'tier_1': [
            ('2020-10-14', '2020-11-04'),
        ],
        'tier_2': [
            ('2020-10-14', '2020-11-04'),
        ],
        'tier_3': [
            ('2020-10-14', '2020-11-04'),
        ],
        'tier_4': [
            ('2020-12-20', '2021-01-05'),
        ],
    }

    # Initialize columns
    for tier in tier_periods:
        df[tier] = 0

    # Fill tier periods
    for tier, periods in tier_periods.items():
        for start, end in periods:
            mask = (df.index >= pd.to_datetime(start)) & (df.index <= pd.to_datetime(end))
            df.loc[mask, tier] = 1

    return df


def enrich_covid_features(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Apply all COVID-related feature enrichments:
        - lockdown indicator
        - tier indicators (1–4)
    '''
    df = df.copy()
    df = add_lockdown_indicator(df)
    df = add_tier_indicators(df)
    return df
