from pathlib import Path
import sys
from matplotlib.lines import Line2D
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pmdarima as pm


# Ensure repo root is on sys.path so `util_functions` can be imported
# Ensure repo root is on sys.path so `util_functions` can be imported
# This uses the script's location to compute the repo root path
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

#functions to enrich the dataset with calendar features 
#(day of week, bank holidays, half term) and covid features (lockdown periods)
#from scripts.n_collisions.config import LONDON_LADS
import util_functions.data_loading as data_utils
import util_functions.calendar_features as cal_utils
import util_functions.covid_features as covid_utils
import util_functions.weather_features as weather_utils

# functions for plotting/eda
import util_functions.plotting_functions as plot_utils
import util_functions.eda_utils as eda_utils
import util_functions.geo_utils as geo_utils

# function to split the data into train, validation and test sets based on date ranges
import util_functions.splits as split_utils

# functions for SARIMA modeling and evaluation
import util_functions.sarima_utils as sarima_utils

# functions for XGBoost modeling and evaluation
import util_functions.xgb_utils as xgb_utils


# ------------------------------
# Parameters and paths
# ------------------------------
# Define data directories
DATA_RAW_DIR = Path('../0_data_raw/accidents')
DATA_CLEAN_DIR = Path('../1_data_clean')
# Define file paths
path_collisions = DATA_RAW_DIR / 'collisions.csv'

GRAPH_ROOT = Path('../4_graphs/n_collisions_met')

EDA_DIR = GRAPH_ROOT / 'eda'
BASELINE_DIR = GRAPH_ROOT / 'baseline'
AUTO_ARIMA_DIR = GRAPH_ROOT / 'auto_arima'
SARIMA_GRID_DIR = GRAPH_ROOT / 'sarima_grid'
SARIMAX_REG_DIR = GRAPH_ROOT / 'sarimax_regressors'
XGB_DIR = GRAPH_ROOT / 'xgboost'
TREE_DIR = GRAPH_ROOT / 'tree'
FOREST_DIR = GRAPH_ROOT / 'forest'
CAT_DIR = GRAPH_ROOT / 'catboost'

# Crear todas las carpetas
for d in [EDA_DIR, BASELINE_DIR, AUTO_ARIMA_DIR, SARIMA_GRID_DIR, SARIMAX_REG_DIR, XGB_DIR, TREE_DIR, FOREST_DIR, CAT_DIR]:
    plot_utils.ensure_dir(d)

ZONE= 'MET'

# ------------------------------
# Data Loading and Preprocessing
# ------------------------------
# loading the daily collisions data
london_districts = [f"E090000{i:02d}" for i in range(1, 34)]

met_daily = data_utils.load_daily_collisions_by_districts(
    path_collisions,
    district_col='local_authority_ons_district',
    districts=london_districts
)

met_daily = met_daily.set_index('date')

# Ensure the index is a complete daily date range, filling missing dates with 0 collisions
met_daily = met_daily.asfreq('D', fill_value=0)

# Enrich with calendar features (day of week, bank holidays, half term)
met_daily = cal_utils.enrich_calendar_features(met_daily)
# Enrich with COVID features (lockdown periods)
met_daily = covid_utils.enrich_covid_features(met_daily)


collisions=pd.read_csv(path_collisions, parse_dates=['date'])
collisions = geo_utils.add_clean_coordinates(collisions)

collisions_met = collisions[
    collisions['local_authority_ons_district'].isin(london_districts)
].copy()



# We need to filter out rows with invalid coordinates before converting to GeoDataFrame
collisions_met = collisions_met[
    collisions_met['new_longitude'].apply(np.isfinite) &
    collisions_met['new_latitude'].apply(np.isfinite)
].copy()
                       
# Enrich with weather-based collision features
met_daily = weather_utils.enrich_weather_features(
    met_daily,
    collisions_met,
    severity_filter=None
)


# ------------------------------
# Calculate weather-related features for SARIMAX with regressors
# ------------------------------

weather_cols = [
    'n_collision_Clear',
    'n_collision_Fog',
    'n_collision_Other_unknown',
    'n_collision_Rain',
    'n_collision_Snow'

]

met_daily= weather_utils.create_lagged_weather_features(
    met_daily,
    weather_cols=weather_cols,
    lags=[1, 7, 14]
)

# ------------------------------
# Add target lags
# ------------------------------
target_lag_regressors = [
    'n_collisions_lag1',   
    'n_collisions_lag7',    
    'n_collisions_lag14']

met_daily['n_collisions_lag1']  = met_daily['n_collisions'].shift(1)
met_daily['n_collisions_lag7']  = met_daily['n_collisions'].shift(7)
met_daily['n_collisions_lag14'] = met_daily['n_collisions'].shift(14)


#  Base columns (calendar and restrictions)
base_regressors = [
    'is_bank_holiday',
    'is_half_term',
    'covid_lockdown'
]

# Dummies for day of the week (dow_1 ... dow_6)
dow_regressors = [
    col for col in met_daily.columns
    if col.startswith('dow_') and col != 'dow_txt'
]

# Lagged weather features (all columns ending with _lagX)
lag_weather_regressors = [
    col for col in met_daily.columns
    if any(col.startswith(wc + '_lag') for wc in weather_cols)
]

# Combine all
regressor_cols = base_regressors + dow_regressors + lag_weather_regressors + target_lag_regressors

# model_df = met_daily.copy()
# model_df = model_df.dropna(subset=regressor_cols)




# ------------------------------
# Split into train and test sets
# ------------------------------
print('Date range:')
print(f'{met_daily.index.min()} to {met_daily.index.max()}')

# Focus on the modern period from 2010 onwards, as the earlier data is more sparse and less reliable
met_daily_modern = met_daily.loc['2010-01-01':].copy()

# Splits
train, val, test = split_utils.temporal_split(
    met_daily_modern,
    train_end='2023-12-31',
    val_end='2024-12-31',
    test_start='2025-01-01'
)


print('\nData split:')
print('-------------------------------')
print(f'Train set date range: {train.index.min()} to {train.index.max()}')
print(f'Validation set date range: {val.index.min()} to {val.index.max()}')
print(f'Test set date range: {test.index.min()} to {test.index.max()}')
print('\nData Shape')
print('-------------------------------')
print(f'Train shape: {train.shape}')
print(f'Validation shape: {val.shape}')
print(f'Test shape: {test.shape}')

# ------------------------------
# Baseline model: Naive forecast
# ------------------------------
# The simplest baseline is to predict that the number of collisions on a given
# day will be the same as the number of collisions 7 days ago (lag 7),
# since we observed a strong weekly seasonality in the data.
val['pred_baseline'] = val['n_collisions'].shift(7)

# However, since the validation set starts in 2022, we can use
# the last 7 days of the training set to fill in the first 7 predictions
# for the validation set
full = pd.concat([train, val])
val['pred_baseline'] = full['n_collisions'].shift(7).loc[val.index]

# Evaluate the baseline model on the validation set
mae_base = mean_absolute_error(
    val['n_collisions'].dropna(),
    val['pred_baseline'].dropna()
)

rmse_base = np.sqrt(mean_squared_error(
    val['n_collisions'].dropna(),
    val['pred_baseline'].dropna()
))

print('Baseline MAE:', mae_base)
print('Baseline RMSE:', rmse_base)

# Plot real vs predicted values for the baseline model
plt.figure(figsize=(12, 5))
plt.plot(val.index, val['n_collisions'], label='Real')
plt.plot(val.index, val['pred_baseline'], label='Baseline prediction')
plt.legend()
plt.title(f'Baseline prediction (lag 7) vs Real values for {ZONE}')
plt.savefig(BASELINE_DIR / 'baseline_prediction.png', dpi=300, bbox_inches='tight')
plt.show()
plt.close()

# Naive MAE
train_pred_naive = train['n_collisions'].shift(7)

naive_mae = mean_absolute_error(
    train['n_collisions'][7:],
    train_pred_naive[7:]
)

mase_baseline = mae_base / naive_mae

# ------------------------------
# AUTO ARIMA/SARIMA
# ------------------------------
auto_model, auto_model_fit, preds, mae_auto, rmse_auto = sarima_utils.run_auto_sarima(
    train=train,
    val=val,
    target='n_collisions',
    exog_cols=None   # without regressors
)

print(type(auto_model))
print(type(auto_model_fit))
print(len(preds))
print(len(val))
print(preds.index[:5])
print(val.index[:5])

print('\nBest model:')
print("Order:", auto_model.order)
print("Seasonal order:", auto_model.seasonal_order)

print("\nSARIMAX summary:")
print(auto_model_fit.summary())   


# Plot residuals
residuals_auto = auto_model_fit.resid
plot_utils.plot_residuals(residuals_auto, seasonal_lags=[7, 14, 21, 28, 35], 
               save=True, save_path=AUTO_ARIMA_DIR, model_name='auto_arima', zone=ZONE)


val['pred_auto_arima'] = preds

# Print metrics for the SARIMA model
print('AUTO ARIMA MAE:', mae_auto)
print('AUTO ARIMA RMSE:', rmse_auto)
print('AUTO ARIMA MASE:', mae_auto / naive_mae)


lb_pvalue_auto = acorr_ljungbox(residuals_auto, lags=[7], return_df=True)['lb_pvalue'].iloc[-1]


# Plot real vs predicted values for the SARIMA model
plot_utils.plot_real_vs_pred(val, 'n_collisions', val['pred_auto_arima'], 
                  'Auto ARIMA', zone=ZONE, save=True, save_path=AUTO_ARIMA_DIR)



# ------------------------------
# ARIMA/SARIMA model sweep
# ------------------------------
sarima_configs = [
    ('m1', (0,1,1), (1,1,1,7)),
    ('m2', (1,0,1), (1,1,1,7)),
    ('m3', (2,0,2), (1,1,1,7)),
    ('m4', (1,0,1), (0,1,1,7)),
]

results = sarima_utils.run_sarima_grid(train, val, target='n_collisions', configs=sarima_configs)

plot_utils.plot_sarima_grid_results(
    results,
    val,
    'n_collisions',
    zone=ZONE,
    save=True,
    save_path=SARIMA_GRID_DIR
)


# ------------------------------
# Model comparison table
# ------------------------------
model_results = []

# Baseline
model_results.append({
    'Model': 'Baseline lag 7',
    'model.order': None,
    'model_seasonal_order': None,
    'AIC': None,
    'mae': mae_base,
    'rmse': rmse_base,
    'mase': mase_baseline,
    'ljung_box_pvalue': None
})

# SARIMA grid models
for model_name, info in results.items():
    model_results.append({
        'Model': f"SARIMA {model_name}",
        'model.order': info['order'],
        'model_seasonal_order': info['seasonal_order'],
        'AIC': info['aic'],
        'mae': info['mae'],
        'rmse': info['rmse'],
        'mase': info['mae'] / naive_mae,
        'ljung_box_pvalue': info['ljung_box_pvalue']
    })

# Auto ARIMA
model_results.append({
    'Model': 'Auto ARIMA',
    'model.order': auto_model.order,
    'model_seasonal_order': auto_model.seasonal_order,
    'AIC': auto_model.aic(),
    'mae': mae_auto,
    'rmse': rmse_auto,
    'mase': mae_auto / naive_mae,   
    'ljung_box_pvalue': lb_pvalue_auto
})

# Convert to DataFrame for better visualization
model_results = pd.DataFrame(model_results)



# ------------------------------
# SARIMAX with exogenous variables
# ------------------------------

# Target variable
y = met_daily_modern['n_collisions']

X_sarimax = met_daily_modern[regressor_cols]


# Split into train, val, test
# y_train_sarimax = y.loc[:'2023-12-31']
# y_val_sarimax   = y.loc['2024-01-01':'2024-12-31']
# 
# X_train_sarimax = X_sarimax.loc[:'2023-12-31']
# X_val_sarimax   = X_sarimax.loc['2024-01-01':'2024-12-31']

y_train_sarimax = y.loc[train.index]
y_val_sarimax   = y.loc[val.index]

X_train_sarimax = X_sarimax.loc[train.index]
X_val_sarimax   = X_sarimax.loc[val.index]




auto_model_reg = pm.auto_arima(
    y_train_sarimax,
    X=X_train_sarimax,
    seasonal=True,
    m=7,              
    stepwise=True,
    trace=True,
    error_action='ignore',
    suppress_warnings=True
)



print(auto_model_reg.summary())
print('\nBest model:')
print(auto_model_reg.order)
print(auto_model_reg.seasonal_order)

# order_sarimax=(3, 1, 1)
# seasonal_order_sarimax=(1, 0, 1, 7)



residuals_reg=auto_model_reg.resid()

# Plot residuals
plot_utils.plot_residuals(residuals_reg, seasonal_lags=[7, 14, 21, 28, 35],
               save=True, save_path=SARIMAX_REG_DIR, model_name='auto_arima_regressors', zone=ZONE)



forecast = auto_model_reg.predict(n_periods=len(val), X=X_val_sarimax)

val['pred_auto_regressors'] = pd.Series(
    forecast,
    index=val.index
)

# Evaluate the SARIMA model on the validation set
mae_reg = mean_absolute_error(
    val['n_collisions'],
    val['pred_auto_regressors']
)

rmse_reg = np.sqrt(mean_squared_error(
    val['n_collisions'],
    val['pred_auto_regressors']
))


# Evaluate the SARIMA model on the validation set
print('AUTO ARIMA MAE:', mae_reg)
print('AUTO ARIMA RMSE:', rmse_reg)

# Plot real vs predicted values for the SARIMA with regressors model
plot_utils.plot_real_vs_pred(
    val_df=val,
    real_col='n_collisions',
    preds=val['pred_auto_regressors'],
    model_name='Auto ARIMA with regressors',
    zone=ZONE,
    save=True,
    save_path=SARIMAX_REG_DIR
)


# add the model with regressors to the model comparison table

lb_pvalue_reg = acorr_ljungbox(residuals_reg, lags=[7], return_df=True)['lb_pvalue'].iloc[-1]

new_row = pd.DataFrame([{
    'Model': 'Auto ARIMA with regressors',
    'model.order': auto_model_reg.order,
    'model_seasonal_order': auto_model_reg.seasonal_order,
    'AIC': auto_model_reg.aic(),
    'mae': mae_reg,
    'rmse': rmse_reg,
    'mase': mae_reg / naive_mae,
    'ljung_box_pvalue': lb_pvalue_reg
}])

model_results = pd.concat([model_results, new_row], ignore_index=True)



# ------------------------------
# XGBoost
# ------------------------------
result = xgb_utils.run_xgb_baseline(
    train=train,
    val=val,
    target_col='n_collisions',
    regressor_cols=regressor_cols
)

xgb_model = result['model']
preds_xgb = result['preds_val']
X_train = result['X_train']
X_val = result['X_val']
y_val = result['y_val']

val["pred_xgb"] = preds_xgb

# Save plots
plot_utils.plot_real_vs_pred(
    val_df=val,
    real_col='n_collisions',
    preds=preds_xgb,
    save=True,
    model_name='XGBoost',
    zone=ZONE,
    save_path=XGB_DIR
)

# Feature importance
imp = pd.Series(xgb_model.feature_importances_, index=X_train.columns)
imp.sort_values().tail(20).plot(kind='barh', figsize=(8,10))
plt.title(f'Feature Importance - XGBoost for {ZONE}')
plt.savefig(XGB_DIR / f'xgb_feature_importance_{ZONE}.png', dpi=300)
plt.show()
plt.close()

# Add to table
new_row = pd.DataFrame([{
    'Model': 'XGBoost',
    'model.order': None,
    'model_seasonal_order': None,
    'AIC': None,
    'mae': result['mae'],
    'rmse': result['rmse'],
    'mase': result['mae'] / naive_mae,
    'ljung_box_pvalue': None
}])

model_results = pd.concat([model_results, new_row], ignore_index=True)
model_results


# -------------------------------------------------------
# RandomGridSearchCV for hyperparameter tuning of XGBoost
# -------------------------------------------------------
# Dataset limpio: target + regresores
xgb_df = met_daily_modern[['n_collisions'] + regressor_cols].copy()

# Splits para tuning
train = xgb_df.loc[:'2023-12-31']
val   = xgb_df.loc['2024-01-01':'2024-12-31']

X_train = train[regressor_cols]
y_train = train['n_collisions']

X_val = val[regressor_cols]
y_val = val['n_collisions']


param_grid = {
    'n_estimators': [500, 1000, 1500, 2000],
    'learning_rate': [0.005, 0.01, 0.02, 0.05],
    'max_depth': [3, 4, 5, 6, 8],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'min_child_weight': [1, 3, 5, 7],
    'gamma': [0, 0.1, 0.3, 0.5],
    'reg_alpha': [0, 0.1, 0.5, 1.0],
    'reg_lambda': [0.1, 0.5, 1.0, 2.0],
    'max_delta_step': [0, 1, 5]
}




best_xgb, preds_best, mae_best, rmse_best, best_params = \
    xgb_utils.run_xgb_tuning(
        X_train, y_train,
        X_val, y_val,
        param_dist=param_grid,
        n_iter=40
    )

val['pred_best_xgb'] = preds_best

plot_utils.plot_real_vs_pred(
    val_df=val,
    real_col='n_collisions',
    preds=preds_best,
    model_name='Best XGBoost',
    zone=ZONE,
    save=True,
    save_path=XGB_DIR
)

model_results = pd.concat([
    model_results,
    pd.DataFrame([{
        'Model': 'Best XGBoost',
        'model.order': None,
        'model_seasonal_order': None,
        'AIC': None,
        'mae': mae_best,
        'rmse': rmse_best,
        'mase': mae_best / naive_mae,
        'ljung_box_pvalue': None
    }])
], ignore_index=True)

model_results


# -------------------------------------------------------
# Decision Tree and Random Forest functions 
# -------------------------------------------------------
import util_functions.tree_utils as tree_utils


dt_model, dt_preds, dt_mae, dt_rmse = tree_utils.run_decision_tree(X_train, y_train, X_val, y_val)
rf_model, rf_preds, rf_mae, rf_rmse = tree_utils.run_random_forest(X_train, y_train, X_val, y_val)
cb_model, cb_preds, cb_mae, cb_rmse = tree_utils.run_catboost(X_train, y_train, X_val, y_val)

val['pred_dt'] = dt_preds
val['pred_rf'] = rf_preds
val['pred_cb'] = cb_preds   



# Decision Tree
plot_utils.plot_real_vs_pred(
    val_df=val,
    real_col='n_collisions',
    preds=dt_preds,
    model_name='Decision Tree',
    save=True,
    zone=ZONE,
    save_path=TREE_DIR
)

# Random Forest
plot_utils.plot_real_vs_pred(
    val_df=val,
    real_col='n_collisions',
    preds=rf_preds,
    model_name='Random Forest',
    save=True,
    zone=ZONE,
    save_path=FOREST_DIR
)

# CatBoost
plot_utils.plot_real_vs_pred(
    val_df=val,
    real_col='n_collisions',
    preds=cb_preds,
    model_name='CatBoost',
    save=True,
    zone=ZONE,
    save_path=CAT_DIR,
    
)


model_results = pd.concat([
    model_results,
    pd.DataFrame([
        {'Model': 'Decision Tree', 'mae': dt_mae, 'rmse': dt_rmse, 'mase': dt_mae / naive_mae},
        {'Model': 'Random Forest', 'mae': rf_mae, 'rmse': rf_rmse, 'mase': rf_mae / naive_mae},
        {'Model': 'CatBoost', 'mae': cb_mae, 'rmse': cb_rmse, 'mase': cb_mae / naive_mae}
    ])
], ignore_index=True)

model_results

# Export model results to CSV

MODEL_RESULTS_DIR='../5_results'
model_results.to_csv(MODEL_RESULTS_DIR + '/results_n_collisions_met.csv', index=False)




# -------------------------------------------------------
# Shap values
# -------------------------------------------------------
import shap

explainer_xgb = shap.Explainer(
    xgb_model.predict,
    X_train,
    feature_names=X_train.columns
)

shap_values_xgb = explainer_xgb(X_val)



# Summary plot
shap.plots.beeswarm(shap_values_xgb, max_display=80, show=False)
plt.title(f'SHAP Summary Plot - XGBoost for {ZONE}')
plt.savefig(XGB_DIR / f'summary_plot_{ZONE}.png', dpi=300, bbox_inches='tight')
plt.close()

# Bar plot
shap.plots.bar(shap_values_xgb, max_display=30, show=False)
plt.title(f'SHAP Bar Plot - XGBoost for {ZONE}')
plt.savefig(XGB_DIR / f'bar_plot_{ZONE}.png', dpi=300, bbox_inches='tight')
plt.close()

# Dependence plot
shap.plots.scatter(shap_values_xgb[:, 'dow_5'], show=False)
shap.plots.scatter(shap_values_xgb[:, 'dow_5'], color=shap_values_xgb[:, 'is_bank_holiday'], show=False)
plt.savefig(XGB_DIR / f'dependence_dow5_{ZONE}.png', dpi=300, bbox_inches='tight')
plt.close()

shap.plots.scatter(shap_values_xgb[:, 'dow_6'], color=shap_values_xgb[:, 'is_bank_holiday'], show=False)
plt.savefig(XGB_DIR / f'dependence_dow6_{ZONE}.png', dpi=300, bbox_inches='tight')
plt.close() 





list(shap_values_xgb.feature_names)

X_val['covid_lockdown'].value_counts()



mean_abs = np.abs(shap_values_xgb.values).mean(axis=0)
pd.Series(mean_abs, index=X_val.columns).sort_values(ascending=False).head(30)


explainer_cb = shap.Explainer(
    cb_model.predict,
    X_train,
    feature_names=X_train.columns
)

shap_values_cb = explainer_cb(X_val)



# Summary plot
shap.plots.beeswarm(shap_values_cb, max_display=80, show=False)
plt.title(f'SHAP Summary Plot - CatBoost for {ZONE}')
plt.savefig(CAT_DIR / f'summary_plot_{ZONE}.png', dpi=300, bbox_inches='tight')
plt.close()

# Bar plot
shap.plots.bar(shap_values_cb, max_display=30, show=False)
plt.title(f'SHAP Bar Plot - CatBoost for {ZONE}')
plt.savefig(CAT_DIR / f'bar_plot_{ZONE}.png', dpi=300, bbox_inches='tight')
plt.close()


# Dependence plot
shap.plots.scatter(shap_values_cb[:, 'dow_5'], show=False)
shap.plots.scatter(shap_values_cb[:, 'dow_5'], color=shap_values_cb[:, 'is_bank_holiday'], show=False)
plt.savefig(CAT_DIR / f'dependence_dow5_{ZONE}.png', dpi=300, bbox_inches='tight')
plt.close()

shap.plots.scatter(shap_values_cb[:, 'dow_6'], color=shap_values_cb[:, 'is_bank_holiday'], show=False)
plt.savefig(CAT_DIR / f'dependence_dow6_{ZONE}.png', dpi=300, bbox_inches='tight')
plt.close()



# -------------------------------------------------------
# Test 2025 Provisional data
# -------------------------------------------------------
# Models were trained on 2010–2023, validated on 2024.
# 2025 provisional data is used as an additional out-of-sample evaluation
# without retraining — demonstrating generalisation to unseen future data.

path_2025 = DATA_RAW_DIR / 'collisions_2025.csv'




# Load collisions_2025 first so we can fix the date format before anything else
collisions_2025 = pd.read_csv(path_2025)  # no parse_dates — we handle it manually
collisions_2025['date'] = pd.to_datetime(collisions_2025['date'], format='%d/%m/%Y')  # Fix 1
collisions_met_2025 = collisions_2025[
    collisions_2025['local_authority_ons_district'].isin(london_districts)
].copy()

collisions_met_2025 = geo_utils.add_clean_coordinates(collisions_met_2025)
collisions_met_2025 = collisions_met_2025[
    collisions_met_2025['new_longitude'].apply(np.isfinite) &
    collisions_met_2025['new_latitude'].apply(np.isfinite)
].copy()

# Load uk_daily_2025 and fix index immediately after setting it
met_daily_2025 = data_utils.load_daily_collisions_by_districts(
    path_2025,
    district_col='local_authority_ons_district',
    districts=london_districts
)
met_daily_2025 = met_daily_2025.set_index('date')
met_daily_2025.index = pd.to_datetime(met_daily_2025.index)  # Fix 2
met_daily_2025 = met_daily_2025.asfreq('D', fill_value=0)

# Enrichment pipeline
met_daily_2025 = cal_utils.enrich_calendar_features(met_daily_2025)
met_daily_2025 = covid_utils.enrich_covid_features(met_daily_2025)

met_daily_2025 = weather_utils.enrich_weather_features(
    met_daily_2025, 
    collisions_met_2025, 
    severity_filter=None
 
)




met_daily_2025 = weather_utils.create_lagged_weather_features(
    met_daily_2025, 
    weather_cols=weather_cols, 
    lags=[1, 7, 14]
)

# Target lags
for lag in [1, 7, 14]:
    met_daily_2025[f'n_collisions_lag{lag}'] = met_daily_2025['n_collisions'].shift(lag)

met_daily_2025 = met_daily_2025.dropna(subset=regressor_cols)

X_test_2025 = met_daily_2025[regressor_cols]
y_test_2025 = met_daily_2025['n_collisions']



# ============================================================
#  EVALUATION ON 2025 PROVISIONAL TEST SET (WITHOUT RETRAINING)
# ============================================================

print("\nEvaluating models on 2025 provisional data...\n")

def eval_metrics(y_true, y_pred):
    return {
        'MAE':  round(mean_absolute_error(y_true, y_pred), 2),
        'RMSE': round(np.sqrt(mean_squared_error(y_true, y_pred)), 2),
        'MASE': round(mean_absolute_error(y_true, y_pred) / naive_mae, 4)
    }

# ------------------------------
# 1. Auto ARIMA (without regressors)
# ------------------------------
# n_periods forecasts beyond the last point the model saw (end of 2023 train data).
# If val (2024) was not fed back into the model, we need to skip the first 365 steps.
# Adjust the slice below depending on whether auto_model was fit only on train or train+val.

all_arima_preds = auto_model.predict(n_periods=365 + len(X_test_2025))
preds_arima_2025 = all_arima_preds[365:]  # skip 2024, keep 2025

# ============================================================
#  SARIMA m1–m4 evaluation on 2025 provisional data
# ============================================================

for model_name, order, seasonal_order in sarima_configs:
    model_fit = results[model_name]['model_fit']
    
    preds = model_fit.predict(
        start=X_test_2025.index[0],
        end=X_test_2025.index[-1]
    )
    
    metrics = eval_metrics(y_test_2025, preds)
    print(f"{model_name}: MAE={metrics['MAE']}, RMSE={metrics['RMSE']}")

# ------------------------------
# 2. SARIMAX with regressors
# ------------------------------
import copy
auto_model_reg_2025 = copy.deepcopy(auto_model_reg)
auto_model_reg_2025.update(
    y_val_sarimax,
    X=X_val_sarimax
)
preds_sarimax_2025 = auto_model_reg_2025.predict(
    n_periods=len(X_test_2025),
    X=X_test_2025
)

# ------------------------------
# 3–7. Tree / Boosting models
# ------------------------------


import xgboost as xgb
# best_xgb is a raw Booster — needs DMatrix
preds_xgb_2025      = xgb_model.predict(X_test_2025)
preds_dt_2025       = dt_model.predict(X_test_2025)
preds_rf_2025       = rf_model.predict(X_test_2025)
preds_cb_2025       = cb_model.predict(X_test_2025)
preds_best_xgb_2025 = best_xgb.predict(xgb.DMatrix(X_test_2025))


# ============================================================
#  Results table
# ============================================================

results_2025 = pd.DataFrame([
    *[
    {
        'Model': f'SARIMA {model_name}',
        **eval_metrics(
            y_test_2025,
            results[model_name]['model_fit'].predict(
                start=X_test_2025.index[0],
                end=X_test_2025.index[-1]
            )
        )
    }
    for model_name, order, seasonal_order in sarima_configs
    ],
    {'Model': 'Auto ARIMA',           **eval_metrics(y_test_2025, preds_arima_2025)},
    {'Model': 'SARIMAX + regressors', **eval_metrics(y_test_2025, preds_sarimax_2025)},
    {'Model': 'XGBoost baseline',     **eval_metrics(y_test_2025, preds_xgb_2025)},
    {'Model': 'XGBoost tuned',        **eval_metrics(y_test_2025, preds_best_xgb_2025)},
    {'Model': 'Decision Tree',        **eval_metrics(y_test_2025, preds_dt_2025)},
    {'Model': 'Random Forest',        **eval_metrics(y_test_2025, preds_rf_2025)},
    {'Model': 'CatBoost',             **eval_metrics(y_test_2025, preds_cb_2025)},
])

print("\nResults 2025:")
print(results_2025.sort_values('MASE').to_string(index=False))

# Export
results_2025.to_csv(MODEL_RESULTS_DIR + '/results_n_collisions_met_2025.csv', index=False)


