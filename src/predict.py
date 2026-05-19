import joblib
import os
import logging
from src.preprocess import preprocess_input

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Global variables for models
_model = None
_stacking_model = None
_le = None
_preprocessor = None
_use_stacking = False


def load_models():
    """Load both models and decide which one to use"""
    global _model, _stacking_model, _le, _preprocessor, _use_stacking

    try:
        artifacts_dir = os.path.join(BASE_DIR, "artifacts")

        # Load original model
        _model = joblib.load(os.path.join(artifacts_dir, "model.pkl"))
        _le = joblib.load(os.path.join(artifacts_dir, "label_encoder.pkl"))
        _preprocessor = joblib.load(os.path.join(artifacts_dir, "preprocessor.pkl"))

        # Try to load stacking model
        stacking_path = os.path.join(artifacts_dir, "stacking_model.pkl")
        if os.path.exists(stacking_path):
            stacking_data = joblib.load(stacking_path)
            if isinstance(stacking_data, dict):
                _stacking_model = stacking_data['stacking_model']
            else:
                _stacking_model = stacking_data
            _use_stacking = True
            logger.info("Stacking model loaded successfully")
        else:
            logger.info("Stacking model not found, using original model only")
            _use_stacking = False

        logger.info("Models loaded successfully")

    except Exception as e:
        logger.error(f"Error loading models: {e}")
        raise


# Load models at module import
load_models()


def make_prediction(data: dict, use_ensemble: bool = True) -> dict:
    """
    Make prediction using the best available model

    Args:
        data: Dictionary containing input features
        use_ensemble: Whether to use stacking model if available

    Returns:
        Dictionary with prediction and confidence
    """
    try:
        # Preprocess input
        df = preprocess_input(data)

        # Select model
        if use_ensemble and _use_stacking and _stacking_model is not None:
            # Stacking model expects encoded features
            X_encoded = _preprocessor.transform(df)
            prediction = _stacking_model.predict(X_encoded)[0]
            probabilities = _stacking_model.predict_proba(X_encoded)[0]
            model_used = "ensemble"
        else:
            # Original model handles preprocessing internally
            prediction = _model.predict(df)[0]
            probabilities = _model.predict_proba(df)[0]
            model_used = "original"

        # Convert to label
        prediction_label = _le.inverse_transform([prediction])[0]
        confidence = float(max(probabilities))

        return {
            "prediction": prediction_label,
            "confidence": round(confidence, 3),
            "model_used": model_used
        }

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {"error": str(e)}


def make_prediction_batch(data_list: list, use_ensemble: bool = True) -> list:
    """Make predictions for multiple inputs"""
    results = []
    for data in data_list:
        result = make_prediction(data, use_ensemble)
        results.append(result)
    return results