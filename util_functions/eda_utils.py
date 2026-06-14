import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf


def plot_distribution(df: pd.DataFrame, col: str, bins: int = 30, save_path: str = None, zone=None):
    """
    Plot histogram + KDE for a given variable.
    """
    plt.figure(figsize=(12, 6))
    sns.histplot(df[col], bins=bins, kde=True)
    plt.title(f'Distribution of {col} in {zone}' if zone else f'Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel('Frequency')
    plt.ylim(bottom=0)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_boxplot(df: pd.DataFrame, col: str, save_path: str = None, zone=None):
    """
    Plot boxplot for a given variable.
    """
    plt.figure(figsize=(12, 6))
    sns.boxplot(x=df[col])
    plt.title(f'Boxplot of {col} in {zone}' if zone else f'Boxplot of {col}')
    plt.xlabel(col)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()



def plot_boxplot_periods(dfs, labels, col, save_path=None, title=None):
    """
    Plot a comparative boxplot for the same variable across multiple periods.

    Parameters
    ----------
    dfs : list of pd.DataFrame
        List of dataframes, each representing a period.
    labels : list of str
        Labels for each dataframe/period.
    col : str
        Column to plot.
    save_path : str or Path, optional
        If provided, saves the figure.
    title : str, optional
        Custom title for the plot.
    """

    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Build long-format dataframe
    df_long = pd.concat(
        [
            df[[col]].assign(period=label)
            for df, label in zip(dfs, labels)
        ],
        ignore_index=True
    )

    # Plot
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df_long, x='period', y=col)

    plt.xlabel("")
    plt.ylabel(col)

    if title is None:
        title = f"Comparison of {col} Across Periods"

    plt.title(title)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()


def plot_time_series(df: pd.DataFrame, col: str, save_path: str = None, zone=None):
    """
    Plot a time series line chart.
    """
    plt.figure(figsize=(14, 6))
    sns.lineplot(x=df.index, y=df[col])
    plt.title(f'Total {col} Over Time in {zone}' if zone else f'Total {col} Over Time')
    plt.xlabel('Date')
    plt.ylabel(col)
    plt.ylim(bottom=0)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

def plot_time_series_multi(dfs, labels, col, save_path=None, title=None, zone=None):
    """
    Plot multiple time series on the same chart.

    Parameters
    ----------
    dfs : list of pd.DataFrame
        List of dataframes, each with a datetime index.
    labels : list of str
        Labels for each dataframe.
    col : str
        Column to plot.
    save_path : str or Path, optional
        If provided, saves the figure.
    title : str, optional
        Custom title.
    zone : str, optional
        Optional zone name for title.
    """

    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(14, 6))

    # Plot each dataframe
    for df, label in zip(dfs, labels):
        sns.lineplot(x=df.index, y=df[col], label=label)

    # Title
    if title is None:
        title = f"Time Series of {col} in {zone}" if zone else f"Time Series of {col}"

    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(col)
    plt.ylim(bottom=0)
    plt.legend(title="Period")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()



def plot_rolling_average(df: pd.DataFrame, col: str, window: int = 365, save_path: str = None, zone=None):
    """
    Plot rolling average for a given variable.
    """
    plt.figure(figsize=(14, 6))
    df[col].rolling(window).mean().plot()
    plt.title(f'Rolling Average of {col} ({window}-day window) in {zone}' if zone else f'Rolling Average of {col} ({window}-day window)')
    plt.xlabel('Date')
    plt.ylabel(col)
    plt.ylim(bottom=0)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_rolling_by_group(df: pd.DataFrame, col: str, group_col: str, window: int = 52, save_path: str = None, zone=None):
    """
    Plot rolling averages grouped by a categorical variable (e.g., day of week).
    """
    plt.figure(figsize=(14, 6))
    for group in sorted(df[group_col].unique()):
        subset = df[df[group_col] == group]
        if subset.empty:
            continue
        subset[col].rolling(window).mean().plot(label=str(group))
    plt.title(f'Rolling Average of {col} by {group_col} ({window}-day window) in {zone}' if zone else f'Rolling Average of {col} by {group_col} ({window}-day window)')
    plt.xlabel('Date')
    plt.ylabel(col)
    plt.legend()
    plt.ylim(bottom=0)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

def plot_grouped_bar(df: pd.DataFrame, col: str, group_col: str, save_path: str = None, zone=None):
    """
    Plot bar chart of mean(col) grouped by group_col.
    Automatically orders:
        - days of week (Mon–Sun)
        - months (1–12)
    """
    data = df.copy()

    # Detect day-of-week text
    if group_col == "dow_txt":
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        data[group_col] = pd.Categorical(data[group_col], categories=order, ordered=True)

    # Detect day-of-week numeric
    elif group_col == "dow":
        order = [0, 1, 2, 3, 4, 5, 6]
        data[group_col] = pd.Categorical(data[group_col], categories=order, ordered=True)

    # Detect month
    elif group_col == "month":
        order = list(range(1, 13))
        data[group_col] = pd.Categorical(data[group_col], categories=order, ordered=True)

    # Group and plot
    grouped = data.groupby(group_col)[col].mean()

    plt.figure(figsize=(10, 5))
    grouped.plot(kind="bar")
    plt.title(f"Average {col} by {group_col} in {zone}" if zone else f"Average {col} by {group_col}")
    plt.xlabel(group_col)
    plt.ylabel(f"Average {col}")
    plt.ylim(bottom=0)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

def plot_seasonal_decomposition(df: pd.DataFrame, col: str, period: int = 7, save_path: str = None, zone=None):
    """
    Perform and plot seasonal decomposition.
    """
    ts = df[col].dropna()
    result = seasonal_decompose(ts, model='additive', period=period)
    result.plot()
    plt.suptitle(f'Seasonal Decomposition of {col} in {zone}' if zone else f'Seasonal Decomposition of {col}', fontsize=14)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_acf_series(df: pd.DataFrame, col: str, lags: int = 30, save_path: str = None, zone=None):
    """
    Plot autocorrelation function for a given variable.
    """
    plt.figure(figsize=(10, 5))
    plot_acf(df[col].dropna(), lags=lags)
    plt.title(f'Autocorrelation of {col} in {zone}' if zone else f'Autocorrelation of {col}')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_stl_decomposition(df, col, period=7, save_path=None, zone=None):
    """
    STL decomposition plot (recommended).
    """
    import matplotlib.pyplot as plt
    from statsmodels.tsa.seasonal import STL

    ts = df[col].dropna()

    stl = STL(ts, period=period, robust=True)
    result = stl.fit()

    fig = result.plot()
    fig.set_size_inches(12, 8)

    title = f"STL Decomposition of {col} in {zone}" if zone else f"STL Decomposition of {col}"
    plt.suptitle(title, fontsize=14)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()


def plot_weather_calendar_heatmap(df, save_path=None, zone=None):
    '''
    Heatmap of average collisions by day of week and weather category.

    Parameters
    ----------
    df : pd.DataFrame
        Daily dataframe enriched with weather features and calendar features.
    save_path : str or Path, optional
        If provided, saves the figure to this path.
    '''

    import matplotlib.pyplot as plt
    import seaborn as sns

    # Identify weather columns
    weather_cols = [c for c in df.columns if c.startswith('n_collision_')]

    if len(weather_cols) == 0:
        raise ValueError("No weather feature columns found (n_collision_*)")

    # Group by day of week (dow_txt already exists in your dataset)
    heatmap_df = df.groupby('dow_txt')[weather_cols].mean()

    # Reorder days of week (optional but nicer)
    order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    heatmap_df = heatmap_df.reindex(order)

    # Plot
    plt.figure(figsize=(14, 6))
    sns.heatmap(
        heatmap_df,
        annot=True,
        fmt=".1f",
        cmap="Blues",
       
        cbar_kws={'label': 'Average Number of Collisions'}
    )
    plt.title(f'Average Number of Collisions by Day of Week and Weather Condition in {zone}' if zone else 'Average Number of Collisions by Day of Week and Weather Condition')
    plt.xlabel('Weather Condition')
    plt.ylabel('Day of Week')
    plt.yticks(rotation=0)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

def plot_weather_calendar_heatmap_percentage(df, save_path=None, zone=None):
    '''
    Heatmap of percentage distribution of collisions by day of week and weather category.

    Parameters
    ----------
    df : pd.DataFrame
        Daily dataframe enriched with weather features and calendar features.
    save_path : str or Path, optional
        If provided, saves the figure to this path.
    zone : str, optional
        If provided, includes the zone name in the plot title.
    '''

    import matplotlib.pyplot as plt
    import seaborn as sns

    # Identify weather columns
    weather_cols = [c for c in df.columns if c.startswith('n_collision_')]

    if len(weather_cols) == 0:
        raise ValueError("No weather feature columns found (n_collision_*)")

    # Group by day of week (mean values)
    heatmap_df = df.groupby('dow_txt')[weather_cols].mean()

    # Convert to percentages row-wise
    heatmap_pct = heatmap_df.div(heatmap_df.sum(axis=1), axis=0) * 100

    # Reorder days of week
    order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    heatmap_pct = heatmap_pct.reindex(order)

    # Plot
    plt.figure(figsize=(14, 6))
    sns.heatmap(
        heatmap_pct,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        cbar_kws={'label': 'Percentage of Collisions (%)'}
    )

    title = (
        f'Percentage Distribution of Collisions by Day of Week and Weather Condition in {zone}'
        if zone else
        'Percentage Distribution of Collisions by Day of Week and Weather Condition'
    )
    plt.title(title)

    plt.xlabel('Weather Condition')
    plt.ylabel('Day of Week')
    plt.yticks(rotation=0)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()
   

def plot_weather_seasonal_heatmap(df, save_path=None, zone=None):
    '''
    Heatmap of average collisions by month and weather category.

    Parameters
    ----------
    df : pd.DataFrame
        Daily dataframe enriched with weather features and calendar features.
        Must contain a 'month' column (1–12) or a datetime index.
    save_path : str or Path, optional
        If provided, saves the figure to this path.
    '''

    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd

    # Identify weather columns
    weather_cols = [c for c in df.columns if c.startswith('n_collision_')]
    if len(weather_cols) == 0:
        raise ValueError('No weather feature columns found (n_collision_*)')

    # Ensure month column exists
    if 'month' not in df.columns:
        df = df.copy()
        df['month'] = df.index.month

    # Group by month
    heatmap_df = df.groupby('month')[weather_cols].mean()

    # Replace month numbers with names
    month_names = {
        1: 'January', 2: 'February', 3: 'March', 4: 'April',
        5: 'May', 6: 'June', 7: 'July', 8: 'August',
        9: 'September', 10: 'October', 11: 'November', 12: 'December'
    }
    heatmap_df.index = heatmap_df.index.map(month_names)

    # Plot
    plt.figure(figsize=(14, 8))
    sns.heatmap(
        heatmap_df,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        linewidths=0.5,
        cbar_kws={'label': 'Avg collisions'}
    )

    plt.title(f"Average Daily Collisions by Month and Weather Conditions in {zone}" if zone else "Average Daily Collisions by Month and Weather Conditions", fontsize=14)
    plt.xlabel("Weather category")
    plt.ylabel("Month")

    plt.tight_layout()

    # 6. Save if requested
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()


def plot_weather_seasonal_heatmap_percentage(df, save_path=None, zone=None):
    '''
    Heatmap of percentage distribution of collisions by month and weather category.

    Parameters
    ----------
    df : pd.DataFrame
        Daily dataframe enriched with weather features and calendar features.
        Must contain a 'month' column (1–12) or a datetime index.
    save_path : str or Path, optional
        If provided, saves the figure to this path.
    zone : str, optional
        If provided, includes the zone name in the plot title.
    '''

    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd

    # Identify weather columns
    weather_cols = [c for c in df.columns if c.startswith('n_collision_')]
    if len(weather_cols) == 0:
        raise ValueError('No weather feature columns found (n_collision_*)')

    # Ensure month column exists
    if 'month' not in df.columns:
        df = df.copy()
        df['month'] = df.index.month

    # Group by month (mean values)
    heatmap_df = df.groupby('month')[weather_cols].mean()

    # Convert to percentages row-wise
    heatmap_pct = heatmap_df.div(heatmap_df.sum(axis=1), axis=0) * 100

    # Replace month numbers with names
    month_names = {
        1: 'January', 2: 'February', 3: 'March', 4: 'April',
        5: 'May', 6: 'June', 7: 'July', 8: 'August',
        9: 'September', 10: 'October', 11: 'November', 12: 'December'
    }
    heatmap_pct.index = heatmap_pct.index.map(month_names)

    # Plot
    plt.figure(figsize=(14, 8))
    sns.heatmap(
        heatmap_pct,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        linewidths=0.5,
        cbar_kws={'label': 'Percentage of Collisions (%)'}
    )

    title = (
        f"Percentage Distribution of Collisions by Month and Weather Conditions in {zone}"
        if zone else
        "Percentage Distribution of Collisions by Month and Weather Conditions"
    )
    plt.title(title, fontsize=14)

    plt.xlabel("Weather category")
    plt.ylabel("Month")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()


def plot_weather_monthly_stacked(df, save_path=None, zone=None):
    ''' 
    Stacked bar chart showing the monthly composition of weather conditions.

    Parameters
    ----------
    df : pd.DataFrame
        Daily dataframe enriched with weather features.
    save_path : str or Path, optional
        If provided, saves the figure to this path.
    zone : str, optional
        If provided, includes the zone in the plot title.
    '''

    import matplotlib.pyplot as plt
    import pandas as pd

    # Identify weather columns
    weather_cols = [c for c in df.columns if c.startswith('n_collision_')]
    if len(weather_cols) == 0:
        raise ValueError('No weather feature columns found (n_collision_*)')

    # Ensure month column exists
    if 'month' not in df.columns:
        df = df.copy()
        df['month'] = df.index.month

    # Aggregate total collisions per month per weather category
    monthly_totals = df.groupby('month')[weather_cols].sum()

    # Convert to proportions
    monthly_props = monthly_totals.div(monthly_totals.sum(axis=1), axis=0)

    # Replace month numbers with names
    month_names = [
        'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'
    ]
    monthly_props.index = month_names

    # Plot
    plt.figure(figsize=(14, 7))

    bottom = None
    for col in weather_cols:
        plt.bar(
            monthly_props.index,
            monthly_props[col],
            bottom=bottom,
            label=col.replace('n_collision_', '')
        )
        bottom = monthly_props[col] if bottom is None else bottom + monthly_props[col]

    plt.title(f'Monthly Composition of Weather Conditions in {zone}' if zone else 'Monthly Composition of Weather Conditions', fontsize=14)
    plt.ylabel('Proportion of collisions')
    plt.xlabel('Month')
    plt.legend(title='Weather', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()


def plot_uk_fatal_clusters(collisions, save_path=None, zone=None):
    import geopandas as gpd
    import matplotlib.pyplot as plt

    # Load world map and filter UK
    world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    uk_map = world[world['name'] == 'United Kingdom']

    # Convert collisions to GeoDataFrame
    gdf = gpd.GeoDataFrame(
        collisions,
        geometry=gpd.points_from_xy(collisions.longitude, collisions.latitude),
        crs="EPSG:4326"
    )

    fatal = gdf[gdf['collision_severity'] == 1]
    nonfatal = gdf[gdf['collision_severity'] != 1]

    fig, ax = plt.subplots(figsize=(8, 10))

    uk_map.plot(ax=ax, color='white', edgecolor='black', linewidth=0.5)

    nonfatal.plot(ax=ax, markersize=2, color='steelblue', alpha=0.25)
    fatal.plot(ax=ax, markersize=8, color='red', alpha=0.8)

    plt.title(f'Fatal vs Non-Fatal Collisions in {zone}' if zone else 'Fatal vs Non-Fatal Collisions in the UK', fontsize=14)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()


def plot_uk_fatal_clusters_by_decade(collisions_sample, zone=None):
    import geopandas as gpd
    import matplotlib.pyplot as plt
    from shapely.geometry import Polygon, MultiPolygon

    # Load UK map
    world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    uk = world[world['name'] == 'United Kingdom'].geometry.values[0]

    decades = sorted(collisions_sample['decade'].unique())
    n = len(decades)

    fig, axes = plt.subplots(
        nrows=n,
        ncols=1,
        figsize=(8, 4*n),
        constrained_layout=True
    )

    if n == 1:
        axes = [axes]

    # Convert UK geometry to Matplotlib patches
    def draw_polygon(ax, geom):
        if isinstance(geom, Polygon):
            xs, ys = geom.exterior.xy
            ax.fill(xs, ys, color="white", edgecolor="black", linewidth=0.5)
        elif isinstance(geom, MultiPolygon):
            for poly in geom.geoms:  # 👈 aquí el cambio
                xs, ys = poly.exterior.xy
                ax.fill(xs, ys, color="white", edgecolor="black", linewidth=0.5)

    # Precompute limits
    xmin, ymin, xmax, ymax = uk.bounds

    for ax, decade in zip(axes, decades):
        subset = collisions_sample[collisions_sample['decade'] == decade]

        fatal = subset[subset['collision_severity'] == 1]
        nonfatal = subset[subset['collision_severity'] != 1]

        # Draw UK map manually
        draw_polygon(ax, uk)

        # Scatter points (stable)
        ax.scatter(
            nonfatal.longitude,
            nonfatal.latitude,
            s=1,
            c="steelblue",
            alpha=0.25
        )

        ax.scatter(
            fatal.longitude,
            fatal.latitude,
            s=8,
            c="red",
            alpha=0.8
        )

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.set_title(f"Fatal vs Non-Fatal Collisions — {decade}s in {zone}" if zone else f"Fatal vs Non-Fatal Collisions — {decade}s", fontsize=12)
        ax.set_axis_off()

    plt.show()



def plot_weather_calendar_heatmap_severity(df, metric_prefix='n_collision_', save_path=None, zone=None):
    '''
    Heatmap of average collisions (or fatalities, etc.) by day of week and weather category.

    Parameters
    ----------
    df : pd.DataFrame
        Daily dataframe enriched with weather features and calendar features.
    metric_prefix : str, default "n_collision_"
        Prefix of the weather columns to plot, e.g.:
            - 'n_collision_'
            - 'n_fatal_'
            - 'n_serious_'
            - 'n_slight_'
    zone : str, optional
        If provided, includes the zone in the plot title.
    save_path : str or Path, optional
        If provided, saves the figure to this path.
    '''

    import matplotlib.pyplot as plt
    import seaborn as sns

    # Identify weather columns dynamically
    weather_cols = [c for c in df.columns if c.startswith(metric_prefix)]

    if len(weather_cols) == 0:
        raise ValueError(f'No weather feature columns found with prefix "{metric_prefix}"')

    # Group by day of week
    heatmap_df = df.groupby('dow_txt')[weather_cols].mean()

    # Reorder days of week
    order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    heatmap_df = heatmap_df.reindex(order)

    # Plot
    plt.figure(figsize=(14, 6))
    sns.heatmap(
        heatmap_df,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        cbar_kws={'label': f'Average {metric_prefix[:-1].replace("_", " ").title()}'}
    )

    plt.title(f'Average {metric_prefix[:-1].replace("_", " ").title()} by Day of Week and Weather Condition in {zone}' if zone else f'Average {metric_prefix[:-1].replace("_", " ").title()} by Day of Week and Weather Condition', fontsize=14)
    plt.xlabel('Weather Condition')
    plt.ylabel('Day of Week')
    plt.yticks(rotation=0)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()


def plot_weather_seasonal_heatmap_severity(df, metric_prefix="n_collision_", save_path=None, zone=None):
    '''
    Heatmap of average collisions (or fatalities, etc.) by month and weather category.

    Parameters
    ----------
    df : pd.DataFrame
        Daily dataframe enriched with weather features and calendar features.
        Must contain a 'month' column (1–12) or a datetime index.
    metric_prefix : str, default "n_collision_"
        Prefix of the weather columns to plot, e.g.:
            - "n_collision_"
            - "n_fatal_"
            - "n_serious_"
            - "n_slight_"
    save_path : str or Path, optional
        If provided, saves the figure to this path.
    '''

    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd

    # Identify weather columns dynamically
    weather_cols = [c for c in df.columns if c.startswith(metric_prefix)]
    if len(weather_cols) == 0:
        raise ValueError(f"No weather feature columns found with prefix '{metric_prefix}'")

    # Ensure month column exists
    if 'month' not in df.columns:
        df = df.copy()
        df['month'] = df.index.month

    # Group by month
    heatmap_df = df.groupby('month')[weather_cols].mean()

    # Replace month numbers with names
    month_names = {
        1: 'January', 2: 'February', 3: 'March', 4: 'April',
        5: 'May', 6: 'June', 7: 'July', 8: 'August',
        9: 'September', 10: 'October', 11: 'November', 12: 'December'
    }
    heatmap_df.index = heatmap_df.index.map(month_names)

    # Plot
    plt.figure(figsize=(14, 8))
    sns.heatmap(
        heatmap_df,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        linewidths=0.5,
        cbar_kws={'label': f"Avg {metric_prefix[:-1].replace('_', ' ').title()}"}
    )

    plt.title(
        f"Average Daily {metric_prefix[:-1].replace('_', ' ').title()} by Month and Weather Conditions in {zone}" if zone else f"Average Daily {metric_prefix[:-1].replace('_', ' ').title()} by Month and Weather Conditions",
        fontsize=14
    )
    plt.xlabel("Weather category")
    plt.ylabel("Month")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()


def plot_weather_monthly_stacked_severity(df, metric_prefix="n_collision_", save_path=None, zone=None):
    ''' 
    Stacked bar chart showing the monthly composition of weather conditions
    for any metric prefix (collisions, fatal, serious, etc.).

    Parameters
    ----------
    df : pd.DataFrame
        Daily dataframe enriched with weather features.
    metric_prefix : str, default "n_collision_"
        Prefix of the weather columns to plot, e.g.:
            - "n_collision_"
            - "n_fatal_"
            - "n_serious_"
            - "n_slight_"
    save_path : str or Path, optional
        If provided, saves the figure to this path.
    '''

    import matplotlib.pyplot as plt
    import pandas as pd

    # Identify weather columns dynamically
    weather_cols = [c for c in df.columns if c.startswith(metric_prefix)]
    if len(weather_cols) == 0:
        raise ValueError(f"No weather feature columns found with prefix '{metric_prefix}'")

    # Ensure month column exists
    if 'month' not in df.columns:
        df = df.copy()
        df['month'] = df.index.month

    # Aggregate totals per month per weather category
    monthly_totals = df.groupby('month')[weather_cols].sum()

    # Convert to proportions
    monthly_props = monthly_totals.div(monthly_totals.sum(axis=1), axis=0)

    # Replace month numbers with names
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    monthly_props.index = month_names

    # Plot
    plt.figure(figsize=(14, 7))

    bottom = None
    for col in weather_cols:
        plt.bar(
            monthly_props.index,
            monthly_props[col],
            bottom=bottom,
            label=col.replace(metric_prefix, '')
        )
        bottom = monthly_props[col] if bottom is None else bottom + monthly_props[col]

    plt.title(
        f'Monthly Composition of {metric_prefix[:-1].replace("_", " ").title()} by Weather Condition in {zone}' if zone else f'Monthly Composition of {metric_prefix[:-1].replace("_", " ").title()} by Weather Condition',
        fontsize=14
    )
    plt.ylabel('Proportion')
    plt.xlabel('Month')
    plt.legend(title='Weather', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()

