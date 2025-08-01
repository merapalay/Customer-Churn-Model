import joblib
import pandas as pd
from pathlib import Path

# Build paths relative to this file to ensure the package can find its assets
BASE_DIR = Path(__file__).resolve(strict=True).parent
ASSETS_PATH = BASE_DIR / "assets"
MODEL_PATH = ASSETS_PATH / "random_forest_model.joblib"
SCALER_PATH = ASSETS_PATH / "scaler.joblib"

# Load the assets at module level
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except FileNotFoundError:
    raise RuntimeError("Model assets not found. Please run the training script first.")


def make_prediction(feature_data: pd.DataFrame):
    """Makes a churn prediction from input feature data."""
    # Ensure columns are in the correct order, though for this synthetic case it's less critical

    # Scale the input data using the loaded scaler
    scaled_features = scaler.transform(feature_data)

    # Make prediction and get probabilities
    prediction = model.predict(scaled_features)
    probability = model.predict_proba(scaled_features)

    # Return a structured result
    return {
        "prediction": "Churn" if prediction[0] == 1 else "No Churn",
        "confidence": f"{max(probability[0]):.2%}",
    }
