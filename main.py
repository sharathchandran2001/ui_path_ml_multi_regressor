# app/main.py
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from .schemas import CSVData, TrainConfig, PredictRecord, GenericResponse
from .trainer import train_baseline, train_with_features, train_xgboost, predict_single
from .utils import load_csv_from_text, feature_engineer
from typing import Any

app = FastAPI(title="UiPath Bot CPU/Memory Predictor", version="1.0")

@app.post("/train", response_model=GenericResponse)
def train_endpoint(data: CSVData, cfg: TrainConfig = TrainConfig()):
    try:
        df = load_csv_from_text(data.csv_text)
        metrics = train_baseline(df, test_size=cfg.test_size, random_state=cfg.random_state)
        return GenericResponse(status="ok", data={"baseline_metrics": metrics})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/feature-engineer", response_model=GenericResponse)
def feature_engineer_endpoint(data: CSVData):
    try:
        df = load_csv_from_text(data.csv_text)
        df_fe = feature_engineer(df)
        # return first 10 rows as sample and columns for brevity
        sample = df_fe.head(10).to_dict(orient="records")
        return GenericResponse(status="ok", data={"sample_rows": sample, "columns": df_fe.columns.tolist()})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train-with-features", response_model=GenericResponse)
def train_with_features_endpoint(data: CSVData, cfg: TrainConfig = TrainConfig()):
    try:
        df = load_csv_from_text(data.csv_text)
        metrics = train_with_features(df, test_size=cfg.test_size, random_state=cfg.random_state)
        return GenericResponse(status="ok", data={"feature_model_metrics": metrics})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train-xgb", response_model=GenericResponse)
def train_xgb_endpoint(data: CSVData, cfg: TrainConfig = TrainConfig()):
    try:
        df = load_csv_from_text(data.csv_text)
        metrics = train_xgboost(df, test_size=cfg.test_size, random_state=cfg.random_state)
        return GenericResponse(status="ok", data={"xgb_metrics": metrics})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/evaluate/baseline", response_model=GenericResponse)
def eval_baseline():
    from .trainer import _artifacts
    try:
        y_test = _artifacts.get('y_test')
        model = _artifacts.get('baseline_model')
        scaler = _artifacts.get('scaler')
        X_test = _artifacts.get('X_test')
        if any(v is None for v in [y_test, model, scaler, X_test]):
            return GenericResponse(status="error", detail="Baseline artifacts not found. Train first.")
        X_test_scaled = scaler.transform(X_test)
        preds = model.predict(X_test_scaled)
        from .trainer import evaluate_metrics
        cpu = evaluate_metrics(y_test['server_cpu_usage_percentage'].values, preds[:,0])
        mem = evaluate_metrics(y_test['server_memory_usage_percentage'].values, preds[:,1])
        return GenericResponse(status="ok", data={"cpu": cpu, "memory": mem})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/evaluate/feature", response_model=GenericResponse)
def eval_feature():
    from .trainer import _artifacts
    try:
        y_test = _artifacts.get('y_test')
        model = _artifacts.get('feature_model')
        scaler = _artifacts.get('scaler')
        X_test = _artifacts.get('X_test')
        if any(v is None for v in [y_test, model, scaler, X_test]):
            return GenericResponse(status="error", detail="Feature-engineered artifacts not found. Train first.")
        X_test_scaled = scaler.transform(X_test)
        preds = model.predict(X_test_scaled)
        from .trainer import evaluate_metrics
        cpu = evaluate_metrics(y_test['server_cpu_usage_percentage'].values, preds[:,0])
        mem = evaluate_metrics(y_test['server_memory_usage_percentage'].values, preds[:,1])
        return GenericResponse(status="ok", data={"cpu": cpu, "memory": mem})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/evaluate/xgb", response_model=GenericResponse)
def eval_xgb():
    from .trainer import _artifacts
    try:
        y_test = _artifacts.get('y_test')
        mlist = _artifacts.get('xgb_models')
        scaler = _artifacts.get('scaler')
        X_test = _artifacts.get('X_test')
        if any(v is None for v in [y_test, mlist, scaler, X_test]):
            return GenericResponse(status="error", detail="XGBoost artifacts not found. Train first.")
        X_test_scaled = scaler.transform(X_test)
        import numpy as np
        preds = np.column_stack([m.predict(X_test_scaled) for m in mlist])
        from .trainer import evaluate_metrics
        cpu = evaluate_metrics(y_test['server_cpu_usage_percentage'].values, preds[:,0])
        mem = evaluate_metrics(y_test['server_memory_usage_percentage'].values, preds[:,1])
        return GenericResponse(status="ok", data={"cpu": cpu, "memory": mem})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict", response_model=GenericResponse)
def predict_endpoint(rec: PredictRecord):
    try:
        rec_dict = rec.dict()
        model = rec_dict.pop('model', 'xgb')
        result = predict_single(rec_dict, model_name=model)
        return GenericResponse(status="ok", data=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
