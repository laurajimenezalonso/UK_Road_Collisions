
from matplotlib.pylab import source
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker  # Import ticker for formatting
import scipy.stats as stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.stattools import acf
import pandas as pd



from pathlib import Path

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def plot_variable_distribution(df, x_var, y_var, source):
    '''
    Plots the distribution of skidding and overturning status from the provided DataFrame.
    Parameters:
    df (pd.DataFrame): DataFrame containing 'label', 'n', and 'pct' columns.
    x_var (str): Column name for x-axis values.
    y_var (str): Column name for y-axis values.
    '''
    fig, ax = plt.subplots(figsize=(15, 6))
    sns.set_theme(style="whitegrid")
    
    # Horizontal barplot (como en tu versión original)
    ax = sns.barplot(
        data=df, 
        x=x_var, 
        y=y_var, 
        color='blue',
        legend=False
    )
    
    # Formato del eje según tu lógica original
    if x_var == 'n':
        ax.xaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, pos: f'{x/1000:,.0f}k')
        )
    else:
        ax.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, pos: f'{x/1000:,.0f}k')
        )

    # Etiquetas de porcentaje (idéntico a tu versión)
    for i, p in enumerate(ax.patches):
        percentage = df.iloc[i]['pct']
        
        if x_var == 'n':
            ax.annotate(
                f'{percentage}%',
                (p.get_width(), p.get_y() + p.get_height() / 2),
                xytext=(5, 0),
                textcoords='offset points',
                va='center'
            )
        else:
            ax.annotate(
                f'{percentage}%',
                (p.get_x() + p.get_width() / 2, p.get_height()),
                xytext=(0, 5),
                textcoords='offset points',
                ha='center',
                va='bottom'
            )
    
    # Títulos y ejes

    x_label = {
    'vehicles': 'Number of Vehicles',
    'collisions': 'Number of Collisions',
    'casualties': 'Number of Casualties'
    }[source]

    source_title = {
    'vehicles': 'Vehicle count of',
    'collisions': 'Collision count of',
    'casualties': 'Casualty count of'
    }[source]


    if x_var == 'n':
        ax.set_title(f'{source_title} {y_var}', fontsize=15)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_var)
    else:
        ax.set_title(f'{x_var} count by {x_label}', fontsize=15)
        ax.set_xlabel(x_var)
        ax.set_ylabel(x_label)
    
    plt.tight_layout()
    
    return fig 
    
def plot_variable_distribution_old(df,x_var,y_var):
    '''
    Plots the distribution of skidding and overturning status from the provided DataFrame.
    Parameters:
    df (pd.DataFrame): DataFrame containing 'label', 'n', and 'pct' columns.
    x_var (str): Column name for x-axis values.
    y_var (str): Column name for y-axis values.
    '''
    plt.figure(figsize=(15, 6))
    sns.set_theme(style="whitegrid")
    
    # Use a barplot (horizontal often looks better for long labels)
    ax = sns.barplot(
        data=df, 
        x=x_var, 
        y=y_var, 
        color='blue', 
        #hue=y_var, 
        legend=False)
    
    if x_var == 'n':
        # Format x-axis to show numbers in thousands with 'k' suffix
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{x/1000:,.0f}k'))
    else:
        # Format y-axis to show numbers with comma as thousand separator
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{x/1000:,.0f}k'))

    # Add percentage labels at the end of each bar
    for i, p in enumerate(ax.patches):
        percentage = df.iloc[i]['pct']
        
        if x_var == 'n':
            ax.annotate(f'{percentage}%', 
                        (p.get_width(), p.get_y() + p.get_height() / 2), 
                        xytext=(5, 0), 
                        textcoords='offset points', 
                        va='center')
        else:
            ax.annotate(f'{percentage}%', 
                    (p.get_x() + p.get_width() / 2, p.get_height()),
                    xytext=(0, 5), 
                    textcoords='offset points', 
                    ha='center',
                    va='bottom')
    
    if x_var == 'n':
        plt.title(f'Vehicle count of {y_var}', fontsize=15)
        plt.xlabel('Number of Vehicles')
        plt.ylabel(f'{y_var}')
        plt.tight_layout()
    
    else:
        plt.title(f'{x_var} count by Number of Vehicles', fontsize=15)
        plt.xlabel(f'{x_var}')
        plt.ylabel('Number of Vehicles')
        plt.tight_layout()
    
    # Show the plot
    plt.show()


def plot_real_vs_pred(val_df: pd.DataFrame,
                      real_col: str,
                      preds,
                      model_name: str,
                      zone=None,
                      figsize=(12, 5),
                      save=False,
                      save_path=None):
    '''
    Plot real vs predicted values for any model.

    Parameters
    ----------
    val_df : pd.DataFrame
        Validation dataframe with datetime index.
    real_col : str
        Column name of the real target values.
    preds : array-like
        Predictions aligned with val_df index.
    model_name : str
        Name of the model to show in the legend.
    figsize : tuple
        Figure size.
    '''

    plt.figure(figsize=figsize)
    plt.plot(val_df.index, val_df[real_col], label='Real')
    plt.plot(val_df.index, preds, label=model_name)
    plt.title(f'Real vs Predicted ({model_name}) for {zone}' if zone else f'Real vs Predicted ({model_name})')
    plt.xlabel('Date')
    plt.ylabel(real_col)
    plt.legend()
    if save and save_path:
        save_path = Path(save_path)
        plt.savefig(save_path / f'{model_name}_real_vs_pred.png',
                    dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

def plot_residuals(residuals, seasonal_lags=[7,14,21],save=False, save_path=None, model_name=None, zone=None):
    fig, axes = plt.subplots(2, 2, figsize=(12,8))

    # Residuals vs time
    axes[0,0].plot(residuals)
    axes[0,0].axhline(0, linestyle='--', color='black')
    axes[0,0].set_title(f"Residuals over time for {zone}" if zone else "Residuals over time")
    
    # Histogram of residuals
    axes[0,1].hist(residuals, bins=30, color='skyblue', edgecolor='black')
    axes[0,1].set_title(f"Histogram of residuals for {zone}" if zone else "Histogram of residuals")
    
    # Q-Q plot of residuals
    stats.probplot(residuals, dist="norm", plot=axes[1,0])
    axes[1,0].set_title(f"Q-Q plot of residuals for {zone}" if zone else "Q-Q plot of residuals")
    
    # ACF of residuals using plot_acf
    plot_acf(residuals, lags=40, ax=axes[1,1])
    axes[1,1].set_title(f"ACF of residuals (lag 0 excluded) for {zone}" if zone else "ACF of residuals (lag 0 excluded)")

    # Ocultar lag 0 ajustando el eje x
    axes[1,1].set_xlim(left=1)

    # Ajustar eje y al rango real de la ACF (sin lag 0)
    acf_vals = acf(residuals, nlags=40)
    axes[1,1].set_ylim(min(acf_vals[1:]) - 0.05, max(acf_vals[1:]) + 0.05)
    
    # Highlight seasonal lags
    ylim = axes[1,1].get_ylim()
    for lag in seasonal_lags:
        axes[1,1].axvline(x=lag, color='red', linestyle='--', alpha=0.7)
        axes[1,1].text(lag, ylim[1]*0.9, f'{lag}', color='red', ha='center')
    
    plt.tight_layout()
    if save and save_path:
        save_path = Path(save_path)
        filename = f'{model_name}_residuals.png'
        plt.savefig(save_path / filename, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

def plot_sarima_grid_results(results, val, target, zone=None, save=False, save_path=None):
    '''
    Generate residual plots and real vs predicted plots
    for each SARIMA model in the grid results.

    Parameters
    ----------
    results : dict
        Output of run_sarima_grid
    val : pd.DataFrame
    target : str
    save : bool
        Whether to save the figures
    save_path : str or None
        Directory where figures will be saved (must end with '/')
    '''

    for model_name, info in results.items():

        preds = info['preds']
        residuals = info['residuals']

        # --- Real vs Pred ---
        plt.figure(figsize=(12,5))
        plt.plot(val.index, val[target], label='Real')
        plt.plot(val.index, preds, label=f'{model_name} Pred')
        plt.title(f'Real vs Predicted - {model_name} for {zone}' if zone else f'Real vs Predicted - {model_name}')
        plt.legend()

        if save and save_path:
            save_path = Path(save_path)
            filename = f'{model_name}_real_vs_pred.png'
            plt.savefig(save_path / filename, dpi=300, bbox_inches='tight')

        plt.show()

        # --- Residuals ---
        plot_residuals(residuals, save=save, save_path=save_path, model_name=model_name, zone=zone)

def plot_zoom(df, title, color):
    fig, ax = plt.subplots(figsize=(8, 10))
    lad.plot(ax=ax, facecolor='none', edgecolor='lightgrey', linewidth=0.5)

    df.plot(ax=ax, markersize=2, color=color, alpha=0.6)

    # Zoom automático
    minx, miny, maxx, maxy = df.total_bounds
    ax.set_xlim(minx - 0.1, maxx + 0.1)
    ax.set_ylim(miny - 0.1, maxy + 0.1)

    ax.set_title(title)
    plt.show()

def plot_zoom_fatal(df_fatal, df_nonfatal, title, color, lad):
    fig, ax = plt.subplots(figsize=(8, 10))
    lad.plot(ax=ax, facecolor='none', edgecolor='lightgrey', linewidth=0.5)

    # No fatales → color más claro
    df_nonfatal.plot(ax=ax, markersize=2, color=color, alpha=0.15)

    # Fatales → color fuerte
    df_fatal.plot(ax=ax, markersize=6, color=color, alpha=0.9)

    # Zoom automático
    minx, miny, maxx, maxy = df_fatal.total_bounds
    ax.set_xlim(minx - 0.1, maxx + 0.1)
    ax.set_ylim(miny - 0.1, maxy + 0.1)

    ax.set_title(title)
    plt.show()



def sample_region(df, n=20000):
    return df.sample(n=min(n, len(df)), random_state=42)