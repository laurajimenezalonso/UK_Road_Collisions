import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
import xgboost as xgb



def add_time_features(df, target_col):
    '''
    Add lag features, rolling windows, and temporal features for XGBoost.
    '''
    df = df.copy()

    # Lags
    for lag in [1, 2, 3, 7, 14, 21]:
        df[f'lag_{lag}'] = df[target_col].shift(lag)

    # Rolling windows
    df['roll7_mean'] = df[target_col].shift(1).rolling(7).mean()
    df['roll7_std']  = df[target_col].shift(1).rolling(7).std()
    df['roll14_mean'] = df[target_col].shift(1).rolling(14).mean()

    # Temporal features (no duplicated day-of-week)
    df['month'] = df.index.month
    df['week'] = df.index.isocalendar().week.astype(int)

    return df


def clean_columns(df):
    '''
    Remove redundant or non-numeric columns.
    '''
    cols_to_drop = [
        'dow_txt', 'dow', 'day_of_week', 
        'n_fatal', 'n_collisions', 'n_serious', 'n_slight'
    ]
    return df.drop(columns=[c for c in cols_to_drop if c in df.columns])


def prepare_xgb_dataset(df, target_col):
    '''
    Prepare dataset for XGBoost forecasting:
    - clean redundant columns
    - add engineered features
    - drop NaN rows created by lags/rolling windows
    '''
    df = df.copy()
    df['y'] = df[target_col]
  
    df = add_time_features(df, target_col)
    df = clean_columns(df)

    df = df.dropna()

    return df


def train_xgb(X_train, y_train):
    '''
    Train a baseline XGBoost model for time series forecasting.
    '''
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='reg:squarederror'
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_val, y_val):
    '''
    Predict and compute MAE and RMSE.
    '''
    preds = model.predict(X_val)
    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    return preds, mae, rmse

def run_xgb_baseline_old(df, target_col, train_end, val_end):
    '''
    Prepare dataset, train XGBoost, and evaluate on validation set. 
    Returns model, predictions, metrics, and validation indices/values.
    '''
    # Prepare dataset
    xgb_df = prepare_xgb_dataset(df, target_col)

    # Split
    train = xgb_df.loc[:train_end]
    val   = xgb_df.loc[val_end[0]:val_end[1]]

    X_train = train.drop(columns=['y'])
    y_train = train['y']

    X_val = val.drop(columns=['y'])
    y_val = val['y']

    # Train
    model = train_xgb(X_train, y_train)

    # Evaluate
    preds, mae, rmse = evaluate_model(model, X_val, y_val)

    return model, preds, mae, rmse, val.index, y_val, X_train

def run_xgb_baseline(train, val, target_col, regressor_cols):
    X_train = train[regressor_cols]
    y_train = train[target_col]

    X_val = val[regressor_cols]
    y_val = val[target_col]

    model = XGBRegressor(...)
    model.fit(X_train, y_train)

    preds = model.predict(X_val)

    mae = mean_absolute_error(y_val, preds)
    rmse = mean_squared_error(y_val, preds, squared=False)

    return model, preds, mae, rmse



def run_xgb_tuning_old(X_train, y_train, X_val, y_val, param_dist, n_iter=40):
    '''
    Ejecuta RandomizedSearchCV para XGBoost y evalúa el mejor modelo.
    '''
    xgb_base = XGBRegressor(
        objective='reg:squarederror',
        random_state=42,
        tree_method='hist'
    )

    random_search = RandomizedSearchCV(
        estimator=xgb_base,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring='neg_mean_absolute_error',
        cv=3,
        verbose=1,
        n_jobs=-1,
        random_state=42
    )

    random_search.fit(X_train, y_train)

    best_model = random_search.best_estimator_

    preds = best_model.predict(X_val)
    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))

    return best_model, preds, mae, rmse, random_search.best_params_




def run_xgb_tuning(
    X_train, y_train,
    X_val, y_val,
    param_dist,
    n_iter=40,
    n_splits=5,
    random_state=42
):
    from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    import numpy as np
    import xgboost as xgb

    # Base model (sklearn wrapper, sin early stopping)
    xgb_model = xgb.XGBRegressor(
        objective='reg:squarederror',
        tree_method='hist',
        eval_metric='rmse',
        random_state=random_state
    )

    # TimeSeriesSplit
    tscv = TimeSeriesSplit(n_splits=n_splits)

    # RandomizedSearchCV
    random_search = RandomizedSearchCV(
        estimator=xgb_model,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring='neg_mean_absolute_error',
        cv=tscv,
        verbose=1,
        random_state=random_state,
        n_jobs=-1
    )

    random_search.fit(X_train, y_train)

    best_params = random_search.best_params_

    # Convertir a DMatrix para usar early stopping
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval   = xgb.DMatrix(X_val,   label=y_val)

    # Entrenar modelo final con early stopping (API nativa)
    final_model = xgb.train(
        params=best_params,
        dtrain=dtrain,
        num_boost_round=5000,
        evals=[(dval, "validation")],
        early_stopping_rounds=50,
        verbose_eval=False
    )

    preds_val = final_model.predict(dval)

    mae = mean_absolute_error(y_val, preds_val)
    rmse = np.sqrt(mean_squared_error(y_val, preds_val))

    return final_model, preds_val, mae, rmse, best_params



#### funcion a llevar a xgb_utils.py para tuning de hiperparámetros de XGBoost con TimeSeriesSplit y RandomizedSearchCV
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

def run_xgb_baseline(train, val, target_col, regressor_cols):
    """
    Entrena un modelo XGBoost baseline sin hacer splits internos.
    Usa exactamente las columnas y los índices de train y val.
    """

    # -----------------------
    # 1. Preparar matrices
    # -----------------------
    X_train = train[regressor_cols]
    y_train = train[target_col]

    X_val = val[regressor_cols]
    y_val = val[target_col]

    # -----------------------
    # 2. Modelo baseline
    # -----------------------
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    # -----------------------
    # 3. Entrenar
    # -----------------------
    model.fit(X_train, y_train)

    # -----------------------
    # 4. Predicciones
    # -----------------------
    preds_val = model.predict(X_val)

    # -----------------------
    # 5. Métricas
    # -----------------------
    mae = mean_absolute_error(y_val, preds_val)
    rmse = mean_squared_error(y_val, preds_val, squared=False)

    # -----------------------
    # 6. Devolver todo lo útil
    # -----------------------
    return {
        'model': model,
        'preds_val': preds_val,
        'mae': mae,
        'rmse': rmse,
        'X_train': X_train,
        'X_val': X_val,
        'y_val': y_val
    }
   