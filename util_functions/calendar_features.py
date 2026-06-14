import pandas as pd
import holidays


def add_day_of_week(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Add day-of-week features:
        - dow (0=Monday, 6=Sunday)
        - dow dummies (dow_1 ... dow_6)
    '''
    df = df.copy()

    # Numeric day of week
    df['dow'] = df.index.dayofweek

    # Numeric day of week
    df['dow_txt'] = df.index.dayofweek
    df['dow_txt'] = df.index.day_name()

    # Dummies (drop_first=True to avoid multicollinearity)
    dow_dummies = pd.get_dummies(df['dow'], prefix='dow', drop_first=True).astype(int)
    df = pd.concat([df, dow_dummies], axis=1)

    return df

def add_month_and_week(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Add month and ISO week number.
    '''
    df = df.copy()
    df['month'] = df.index.month
    df['week'] = df.index.isocalendar().week.astype(int)
    return df


def add_half_term_indicator(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Add a binary indicator for UK half-term school holidays.
    Uses the generate_half_term_dates() function.
    '''
    df = df.copy()
    start_year = df.index.min().year
    end_year = df.index.max().year

    half_term_dates = generate_half_term_dates(start_year, end_year)
    df['is_half_term'] = df.index.isin(half_term_dates).astype(int)

    return df


def add_bank_holidays(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Add a binary indicator for UK bank holidays.
    '''
    df = df.copy()
    start_year = df.index.min().year
    end_year = df.index.max().year

    uk_holidays = holidays.UK(years=range(start_year, end_year + 1))
    df['is_bank_holiday'] = df.index.isin(uk_holidays).astype(int)

    return df


def enrich_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Apply all calendar-related feature enrichments:
        - day of week
        - month and week
        - half-term
        - bank holidays
    '''
    df = df.copy()
    df = add_day_of_week(df)
    df = add_month_and_week(df)
    df = add_half_term_indicator(df)
    df = add_bank_holidays(df)
    return df


def generate_half_term_dates(start_year, end_year):
    half_terms = []

    for year in range(start_year, end_year + 1):
        # FEBRUARY HALF TERM (approx 3rd week of Feb)
        feb_start = pd.to_datetime(f'{year}-02-12')  # flexible window
        feb_end   = feb_start + pd.Timedelta(days=7)
        half_terms.append(pd.date_range(feb_start, feb_end))

        # MAY HALF TERM (last week of May)
        may_start = pd.to_datetime(f'{year}-05-25')
        may_end   = may_start + pd.Timedelta(days=7)
        half_terms.append(pd.date_range(may_start, may_end))

        # OCTOBER HALF TERM (last week of October)
        oct_start = pd.to_datetime(f'{year}-10-25')
        oct_end   = oct_start + pd.Timedelta(days=7)
        half_terms.append(pd.date_range(oct_start, oct_end))

    # Flatten
    all_dates = pd.DatetimeIndex([])

    for rng in half_terms:
        all_dates = all_dates.union(rng)

    return all_dates


