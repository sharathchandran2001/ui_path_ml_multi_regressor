# app/schemas.py
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class CSVData(BaseModel):
    """Paste CSV text (including header)."""
    csv_text: str = Field(..., description="CSV content as string (include header)")

class TrainConfig(BaseModel):
    test_size: float = Field(0.2, ge=0.01, le=0.5)
    random_state: int = Field(42)

class PredictRecord(BaseModel):
    uipath_agent_id: int
    server_cpu_allocation: float
    server_memory_allocation: float
    transaction_name: str
    transaction_complexity: float
    transaction_volume: float
    transaction_duration: float
    model: Optional[str] = Field("xgb", description="Which model to use: baseline | feature | xgb")

class GenericResponse(BaseModel):
    status: str
    detail: Optional[str] = None
    data: Optional[Dict[str, Any]] = None
