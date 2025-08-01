import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from pathlib import Path


def train_and_save_model():
    """Generates data, trains a model, and saves it along with the scaler."""
    print("Generating synthetic customer data...")
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        n_classes=2,
        flip_y=0.15,
        random_state=42,
    )

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training model and scaler...")
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Define asset directory
    ASSETS_PATH = Path(__file__).parent / "assets"
    ASSETS_PATH.mkdir(exist_ok=True)  # Ensure the directory exists

    # Save the assets
    print(f"Saving assets to {ASSETS_PATH}...")
    joblib.dump(model, ASSETS_PATH / "random_forest_model.joblib")
    joblib.dump(scaler, ASSETS_PATH / "scaler.joblib")
    print("Training complete. Model and scaler have been saved.")


if __name__ == "__main__":
    train_and_save_model()
