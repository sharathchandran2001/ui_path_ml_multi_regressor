# app/trainer.py
import os
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from .utils import apply_label_encoding, feature_engineer, get_feature_columns

# Globals to store models / artifacts in memory
_artifacts = {
    'baseline_model': None,
    'feature_model': None,
    'xgb_models': None,      # list of two xgb estimators for multioutput
    'scaler': None,
    'label_encoders': {},
    'X_test': None,
    'y_test': None,
    'feature_columns': None,
}

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

def _save_artifact(name: str, obj):
    path = os.path.join(MODELS_DIR, f"{name}.pkl")
    joblib.dump(obj, path)
    return path

def _load_artifact(name: str):
    path = os.path.join(MODELS_DIR, f"{name}.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return None

def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {'mae': float(mae), 'mse': float(mse), 'rmse': float(rmse), 'r2': float(r2)}

def train_baseline(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
    # label encode categorical columns (uipath_agent_id and transaction_name)
    df = df.copy()
    cols_to_encode = ['uipath_agent_id', 'transaction_name']
    df, encoders = apply_label_encoding(df, cols_to_encode)

    feature_cols = get_feature_columns(with_features=False)
    target_cols = ['server_cpu_usage_percentage', 'server_memory_usage_percentage']

    X = df[feature_cols]
    y = df[target_cols]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = MultiOutputRegressor(RandomForestRegressor(random_state=random_state))
    model.fit(X_train_scaled, y_train)

    # store artifacts
    _artifacts['baseline_model'] = model
    _artifacts['scaler'] = scaler
    _artifacts['label_encoders'] = encoders
    _artifacts['X_test'] = X_test
    _artifacts['y_test'] = y_test
    _artifacts['feature_columns'] = feature_cols

    _save_artifact('baseline_model', model)
    _save_artifact('scaler', scaler)
    _save_artifact('label_encoders', encoders)

    # evaluate
    y_pred = model.predict(X_test_scaled)
    cpu_metrics = evaluate_metrics(y_test['server_cpu_usage_percentage'].values, y_pred[:,0])
    mem_metrics = evaluate_metrics(y_test['server_memory_usage_percentage'].values, y_pred[:,1])

    return {'cpu': cpu_metrics, 'memory': mem_metrics}

def train_with_features(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
    df = df.copy()
    # encode first
    cols_to_encode = ['uipath_agent_id', 'transaction_name']
    df, encoders = apply_label_encoding(df, cols_to_encode)

    # feature engineering
    df = feature_engineer(df)
    feature_cols = get_feature_columns(with_features=True)
    target_cols = ['server_cpu_usage_percentage', 'server_memory_usage_percentage']

    X = df[feature_cols]
    y = df[target_cols]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = MultiOutputRegressor(RandomForestRegressor(random_state=random_state))
    model.fit(X_train_scaled, y_train)

    # store artifacts
    _artifacts['feature_model'] = model
    _artifacts['scaler'] = scaler
    _artifacts['label_encoders'] = encoders
    _artifacts['X_test'] = X_test
    _artifacts['y_test'] = y_test
    _artifacts['feature_columns'] = feature_cols

    _save_artifact('feature_model', model)
    _save_artifact('scaler', scaler)
    _save_artifact('label_encoders', encoders)

    # evaluate
    y_pred = model.predict(X_test_scaled)
    cpu_metrics = evaluate_metrics(y_test['server_cpu_usage_percentage'].values, y_pred[:,0])
    mem_metrics = evaluate_metrics(y_test['server_memory_usage_percentage'].values, y_pred[:,1])

    return {'cpu': cpu_metrics, 'memory': mem_metrics}

def train_xgboost(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42,
                  param_grid: dict = None) -> Dict[str, Any]:
    """
    Trains two XGBRegressor models (one per target) using GridSearchCV wrapped in MultiOutput.
    Will auto-select CV folds based on training size to avoid the 'n_splits > n_samples' error.
    Returns metrics for CPU and memory predictions.
    """
    df = df.copy()
    # Always perform feature engineering for xgb stage (as in your flow)
    cols_to_encode = ['uipath_agent_id', 'transaction_name']
    df, encoders = apply_label_encoding(df, cols_to_encode)
    df = feature_engineer(df)
    feature_cols = get_feature_columns(with_features=True)
    target_cols = ['server_cpu_usage_percentage', 'server_memory_usage_percentage']

    X = df[feature_cols]
    y = df[target_cols]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # default param grid if not provided
    if param_grid is None:
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [3, 5],
            'learning_rate': [0.05, 0.1]
        }

    # choose CV folds dynamically (min 2)
    cv = 3 if len(X_train) >= 3 else 2

    # we'll run GridSearchCV per-output using MultiOutputRegressor that wraps GridSearchCV
    base = XGBRegressor(objective='reg:squarederror', random_state=random_state)

    grid = GridSearchCV(base, param_grid, cv=cv, scoring='r2', n_jobs=-1)
    multi = MultiOutputRegressor(grid)
    multi.fit(X_train_scaled, y_train)

    # extract best estimators (one per output)
    best_estimators = [est.best_estimator_ for est in multi.estimators_]

    # store
    _artifacts['xgb_models'] = best_estimators
    _artifacts['scaler'] = scaler
    _artifacts['label_encoders'] = encoders
    _artifacts['X_test'] = X_test
    _artifacts['y_test'] = y_test
    _artifacts['feature_columns'] = feature_cols

    _save_artifact('xgb_models', best_estimators)
    _save_artifact('scaler', scaler)
    _save_artifact('label_encoders', encoders)

    # predict and evaluate
    preds = np.column_stack([m.predict(X_test_scaled) for m in best_estimators])
    cpu_metrics = evaluate_metrics(y_test['server_cpu_usage_percentage'].values, preds[:,0])
    mem_metrics = evaluate_metrics(y_test['server_memory_usage_percentage'].values, preds[:,1])

    return {'cpu': cpu_metrics, 'memory': mem_metrics}

def predict_single(record: dict, model_name: str = 'xgb') -> dict:
    """
    record: dict with all base+derived fields if using feature model/xgb.
    model_name: 'baseline' | 'feature' | 'xgb'
    """
    # must have trained artifacts
    if _artifacts['scaler'] is None or _artifacts['label_encoders'] is None:
        raise RuntimeError("Models/scaler not found. Train first.")

    # prepare df
    # ensure label encoding uses stored encoders (note: in this simple implementation we re-fit encoders
    # during training and return encoders; here we assume same categories are used)
    df = pd.DataFrame([record])
    # apply same encoding (safe cast to str)
    encs = _artifacts['label_encoders']
    for c, le in encs.items():
        if c in df.columns:
            # If value unseen, transform will raise — map unseen to a new label by adding it temporarily.
            val = df.at[0, c]
            try:
                df[c] = le.transform([str(val)])
            except Exception:
                # extend encoder mapping for unseen value - simple append
                classes = list(le.classes_) + [str(val)]
                le.classes_ = np.array(classes)
                df[c] = le.transform([str(val)])

    # decide features
    if model_name == 'baseline':
        cols = get_feature_columns(with_features=False)
        m = _artifacts.get('baseline_model')
    elif model_name == 'feature':
        # ensure derived features exist
        df = feature_engineer(df)
        cols = get_feature_columns(with_features=True)
        m = _artifacts.get('feature_model')
    else:  # xgb
        df = feature_engineer(df)
        cols = get_feature_columns(with_features=True)
        m = _artifacts.get('xgb_models')

    # check model availability
    if m is None:
        raise RuntimeError(f"Requested model '{model_name}' is not trained yet.")

    X = df[cols].values.astype(float)
    X_scaled = _artifacts['scaler'].transform(X)

    if model_name == 'xgb':
        # two estimators
        preds = [est.predict(X_scaled)[0] for est in m]
        return {'cpu_pred': float(preds[0]), 'memory_pred': float(preds[1])}
    else:
        preds = m.predict(X_scaled)[0]
        return {'cpu_pred': float(preds[0]), 'memory_pred': float(preds[1])}
