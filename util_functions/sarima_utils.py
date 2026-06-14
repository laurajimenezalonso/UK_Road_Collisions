import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
import pmdarima as pm


# ============================================================
# AUTO-SARIMA
# ============================================================

def run_auto_sarima(train, val, target, exog_cols=None, seasonal_period=7):
    y_train = train[target]
    y_val = val[target]

    X_train = train[exog_cols] if exog_cols else None
    X_val = val[exog_cols] if exog_cols else None

    # Auto-Sarima to find best (p,d,q)(P,D,Q,s)
    auto_model = pm.auto_arima(
        y=y_train,
        exogenous=X_train,
        seasonal=True,
        m=seasonal_period,
        d=0,
        D=1,
    
        start_p=0,
        start_q=0,
        start_P=0,
        start_Q=0,
    
        max_p=3,
        max_q=3,
        max_P=3,
        max_Q=3,
        
        trace=True,
        error_action='ignore',
        suppress_warnings=True,
        stepwise=True,
        information_criterion="bic"
    )

    # Construct SARIMAX model with the best parameters found by auto_arima
    model = SARIMAX(
        y_train,
        exog=X_train,
        order=auto_model.order,
        seasonal_order=auto_model.seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    # Fit the model
    model_fit = model.fit(disp=False)

    # Predict on validation set
    preds = model_fit.predict(
        start=val.index[0],
        end=val.index[-1],
        exog=X_val
    )

    # Metrics
    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))

    # Return necessary objects
    return auto_model, model_fit, preds, mae, rmse


def run_auto_sarima_log(train, val, target_log, target_real, exog_cols=None, seasonal_period=7):

    y_train = train[target_log]
    y_val_log = val[target_log]
    y_val_real = val[target_real]

    X_train = train[exog_cols] if exog_cols else None
    X_val = val[exog_cols] if exog_cols else None

    # Auto-ARIMA
    auto_model = pm.auto_arima(
        y=y_train,
        exogenous=X_train,
        seasonal=True,
        m=seasonal_period,
        d=0,
        D=1,
        start_p=0,
        start_q=0,
        start_P=0,
        start_Q=0,
        max_p=3,
        max_q=3,
        max_P=3,
        max_Q=3,
        trace=True,
        error_action='ignore',
        suppress_warnings=True,
        stepwise=True,
        information_criterion="bic"
    )

    # SARIMAX final
    model = SARIMAX(
        y_train,
        exog=X_train,
        order=auto_model.order,
        seasonal_order=auto_model.seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    model_fit = model.fit(disp=False)

    # Predict on validation set (log scale)
    preds_log = model_fit.predict(
        start=val.index[0],
        end=val.index[-1],
        exog=X_val
    )

    # Back-transform to original scale
    preds = np.exp(preds_log) - 1

    # Metrics in original scale
    mae = mean_absolute_error(y_val_real, preds)
    rmse = np.sqrt(mean_squared_error(y_val_real, preds))

    return auto_model, model_fit, preds_log, preds, mae, rmse
# ============================================================
# MANUAL SARIMA / SARIMAX
# ============================================================

def run_sarimax(train, val, target_log, target_real, order, seasonal_order, exog_cols=None):
    y_train = train[target_log]
    y_val_log = val[target_log]
    y_val_real = val[target_real]

    X_train = train[exog_cols] if exog_cols else None
    X_val = val[exog_cols] if exog_cols else None

    model = SARIMAX(
        y_train,
        exog=X_train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    model_fit = model.fit(disp=False)

    preds_log = model_fit.predict(
        start=y_val_log.index[0],
        end=y_val_log.index[-1],
        exog=X_val
    )

    preds = np.exp(preds_log) - 1   

    mae = mean_absolute_error(y_val_real, preds)
    rmse = np.sqrt(mean_squared_error(y_val_real, preds))

    return model, model_fit, preds, mae, rmse


def run_sarimax(train, val, target, order, seasonal_order, exog_cols=None):
    y_train = train[target]
    y_val = val[target]

    X_train = train[exog_cols] if exog_cols else None
    X_val = val[exog_cols] if exog_cols else None

    model = SARIMAX(
        y_train,
        exog=X_train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    model_fit = model.fit(disp=False)

    preds = model_fit.predict(
        start=y_val.index[0],
        end=y_val.index[-1],
        exog=X_val
    )

    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))

    return model, model_fit, preds, mae, rmse


# ============================================================
# SARIMA GRID SEARCH (SIN REGRESORES)
# ============================================================

def run_sarima_grid(train, val, target, configs):
    """
    Run multiple SARIMA models and return a dictionary of results.

    Parameters
    ----------
    train : pd.DataFrame
    val : pd.DataFrame
    target : str
    configs : list of tuples
        Example:
        [
            ('m1', (1,0,1), (1,1,1,7)),
            ('m2', (2,0,2), (1,1,1,7)),
        ]

    Returns
    -------
    results : dict
        Dictionary with metrics and model objects.
    """

    results = {}

    for model_name, order, seasonal_order in configs:

        model = SARIMAX(
            train[target],
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        model_fit = model.fit(disp=False)
        residuals = model_fit.resid

        preds = model_fit.predict(
            start=val.index[0],
            end=val.index[-1]
        )

        mae = mean_absolute_error(val[target], preds)
        rmse = np.sqrt(mean_squared_error(val[target], preds))
        lb_pvalue = acorr_ljungbox(residuals, lags=[7], return_df=True)['lb_pvalue'].iloc[-1]

        results[model_name] = {
            'order': order,
            'seasonal_order': seasonal_order,
            'aic': model_fit.aic,
            'mae': mae,
            'rmse': rmse,
            'ljung_box_pvalue': lb_pvalue,
            'model_fit': model_fit,
            'preds': preds,
            'residuals': residuals
        }

    return results

def run_sarima_grid_log(train, val, target_log, target_real, configs):
    """
    Run multiple SARIMA models on log-transformed data and return a dictionary of results.

    Parameters
    ----------
    train : pd.DataFrame
    val : pd.DataFrame
    target_log : str
    target_real : str
    configs : list of tuples
        Example:
        [
            ('m1', (1,0,1), (1,1,1,7)),
            ('m2', (2,0,2), (1,1,1,7)),
        ]

    Returns
    -------
    results : dict
        Dictionary with metrics and model objects.
    """

    results = {}

    for model_name, order, seasonal_order in configs:

        model = SARIMAX(
            train[target_log],
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        model_fit = model.fit(disp=False)
        residuals = model_fit.resid

        preds_log = model_fit.predict(
            start=val.index[0],
            end=val.index[-1]
        )

        preds = np.exp(preds_log) - 1

        mae = mean_absolute_error(val[target_real], preds)
        rmse = np.sqrt(mean_squared_error(val[target_real], preds))
        lb_pvalue = acorr_ljungbox(residuals, lags=[7], return_df=True)['lb_pvalue'].iloc[-1]

        results[model_name] = {
            'order': order,
            'seasonal_order': seasonal_order,
            'aic': model_fit.aic,
            'mae': mae,
            'rmse': rmse,
            'ljung_box_pvalue': lb_pvalue,
            'model_fit': model_fit,
            'preds': preds,
            'residuals': residuals
        }

    return results

# ============================================================
# AUTO SARIMAX WITH REGRESSORS
# ============================================================


def run_auto_sarimax_regressors(train, val, target, exog_cols, seasonal_period=7):
    """
    Auto-ARIMA with exogenous regressors (SARIMAX).
    Returns:
        auto_model, model_fit, preds, mae, rmse, residuals
    """

    y_train = train[target]
    y_val = val[target]

    X_train = train[exog_cols]
    X_val = val[exog_cols]

    # Auto-ARIMA with regressors
    auto_model = pm.auto_arima(
        y_train,
        X=X_train,
        seasonal=True,
        m=seasonal_period,
        stepwise=True,
        trace=True,
        error_action='ignore',
        suppress_warnings=True
    )

    # Fit SARIMAX with selected orders
    model = SARIMAX(
        y_train,
        exog=X_train,
        order=auto_model.order,
        seasonal_order=auto_model.seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    model_fit = model.fit(disp=False)

    # Predict on validation set
    preds = model_fit.predict(
        start=val.index[0],
        end=val.index[-1],
        exog=X_val
    )

    # Metrics
    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))

    # Residuals
    residuals = model_fit.resid

    return auto_model, model_fit, preds, mae, rmse, residuals




import statsmodels.api as sm

def run_sarimax_with_params(train, val, target, exog_cols, order, seasonal_order):
    '''
    Fit a SARIMAX model with fixed order and seasonal_order.
    Works with or without exogenous regressors.
    Returns:
        model_fit, preds, mae, rmse, residuals
    '''

    # Target
    y_train = train[target]
    y_val = val[target]

    # Regressors (optional)
    if exog_cols is not None:
        X_train = train[exog_cols]
        X_val = val[exog_cols]
    else:
        X_train = None
        X_val = None

    # Fit SARIMAX
    model = SARIMAX(
        y_train,
        exog=X_train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    model_fit = model.fit(disp=False)

    # Predict on validation set
    preds = model_fit.predict(
        start=val.index[0],
        end=val.index[-1],
        exog=X_val
    )

    # Metrics
    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))

    # Residuals
    residuals = model_fit.resid

    return model_fit, preds, mae, rmse, residuals