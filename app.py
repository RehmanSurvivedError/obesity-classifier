from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
from typing import Optional
from src.predict import make_prediction

app = FastAPI(
    title="Obesity Predictor",
    description="Advanced Obesity Level Prediction API with Ensemble Learning",
    version="2.0.0"
)


class DataFeatures(BaseModel):
    Age: float
    Height: float
    Weight: float
    Gender: str
    family_history_with_overweight: str
    FAVC: str
    FCVC: float
    NCP: float
    CAEC: str
    CH2O: float
    FAF: float
    TUE: float
    use_ensemble: Optional[bool] = True


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    prediction: str
    confidence: float
    model_used: str


@app.get("/")
def root():
    return {
        "message": "Obesity Prediction API is running",
        "version": "2.0.0",
        "models": ["original", "ensemble (if available)"]
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
def predict(data: DataFeatures):
    result = make_prediction(data.dict(), use_ensemble=data.use_ensemble)

    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])

    return PredictionResponse(**result)


@app.post("/predict/batch")
def predict_batch(data_list: list[DataFeatures]):
    results = []
    for data in data_list:
        result = make_prediction(data.dict())
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        results.append(result)
    return {"predictions": results}