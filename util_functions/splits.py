import pandas as pd


def temporal_split(
    df: pd.DataFrame,
    train_end: str,
    val_end: str,
    test_start: str = None
):
    '''
    Perform a clean temporal split into train, validation, and test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Time-indexed DataFrame.
    train_end : str
        Last date of the training set (inclusive).
    val_end : str
        Last date of the validation set (inclusive).
    test_start : str, optional
        First date of the test set. If None, it is inferred as val_end + 1 day.

    Returns
    -------
    train : pd.DataFrame
    val : pd.DataFrame
    test : pd.DataFrame
    '''
    df = df.copy()

    # Ensure datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError('DataFrame index must be a DatetimeIndex.')

    # Infer test_start if not provided
    if test_start is None:
        test_start = (pd.to_datetime(val_end) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')

    train = df.loc[:train_end]
    val = df.loc[train_end:val_end].iloc[1:]  # avoid overlap
    test = df.loc[test_start:]

    return train, val, test
