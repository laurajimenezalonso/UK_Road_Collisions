from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostRegressor

def run_decision_tree(X_train, y_train, X_val, y_val, max_depth=None, random_state=42):
    """
    Train a Decision Tree Regressor and evaluate on validation set.
    """

    model = DecisionTreeRegressor(
        max_depth=max_depth,
        random_state=random_state
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_val)

    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))

    return model, preds, mae, rmse


def run_random_forest(
    X_train, y_train,
    X_val, y_val,
    n_estimators=300,
    max_depth=None,
    random_state=42,
    n_jobs=-1
):
    """
    Train a Random Forest Regressor and evaluate on validation set.
    """

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=n_jobs
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_val)

    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))

    return model, preds, mae, rmse



def run_catboost(
    X_train, y_train,
    X_val, y_val,
    iterations=1000,
    learning_rate=0.03,
    depth=6,
    random_state=42
):
    """
    Train a CatBoost Regressor and evaluate on validation set.
    """

    model = CatBoostRegressor(
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        loss_function='RMSE',
        random_seed=random_state,
        verbose=False,
        allow_writing_files=False
    )

    model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)
    preds = model.predict(X_val)

    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))

    return model, preds, mae, rmse
