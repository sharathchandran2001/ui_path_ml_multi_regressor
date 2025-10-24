uvicorn app.main:app --reload --port 8000

POST /train — trains baseline RandomForest (no feature engineering).

POST /feature-engineer — returns the feature-engineered dataset (or can store it globally).

POST /train-with-features — trains RandomForest on engineered features.

POST /train-xgb — hyperparameter-tunes & trains XGBoost (auto-adjusts CV folds).

GET /evaluate/baseline — metrics for baseline RF.

GET /evaluate/feature — metrics for feature-engineered RF.

GET /evaluate/xgb — metrics for tuned XGBoost.

POST /predict — predict CPU & memory for a single record (choose model: baseline|feature|xgb).

fastapi_uipath/
├── app
│   ├── main.py         # FastAPI app / endpoints
│   ├── schemas.py      # Pydantic models
│   ├── trainer.py      # training, eval utilities
│   └── utils.py        # feature engineering, metrics helpers
├── models/             # saved artifacts (created at runtime)
└── requirements.txt
