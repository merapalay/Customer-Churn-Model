import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import make_classification

def create_and_save_data():
    """Generates a synthetic customer churn dataset and saves it to a CSV file."""
    print("Generating synthetic customer data...")
    # Create a reproducible synthetic dataset
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        n_classes=2,
        flip_y=0.15, # Adds some noise to make it realistic
        random_state=42
    )
    
    # Create a DataFrame
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['churn'] = y
    
    # Save to CSV
    df.to_csv('churn_data.csv', index=False)
    print("Data saved to churn_data.csv")
    return 'churn_data.csv'

def train_churn_model(data_path):
    """Loads data, trains, and evaluates churn prediction models."""
    # 1. Load Data
    print("\nLoading data...")
    df = pd.read_csv(data_path)

    # 2. Data Preprocessing & Feature Engineering
    print("Preparing data for modeling...")
    X = df.drop('churn', axis=1)
    y = df['churn']

    # Splitting data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scaling features (important for Logistic Regression)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # 3. Train Models
    print("Training models...")
    
    # --- Logistic Regression ---
    log_reg = LogisticRegression(random_state=42)
    log_reg.fit(X_train, y_train)
    
    # --- Random Forest ---
    rand_forest = RandomForestClassifier(n_estimators=100, random_state=42)
    rand_forest.fit(X_train, y_train)

    # 4. Evaluate Models
    print("\n--- Model Evaluation ---")
    
    # Predictions
    y_pred_log_reg = log_reg.predict(X_test)
    y_pred_rand_forest = rand_forest.predict(X_test)
    
    # Accuracy Scores
    acc_log_reg = accuracy_score(y_test, y_pred_log_reg)
    acc_rand_forest = accuracy_score(y_test, y_pred_rand_forest)

    print(f"🎯 Logistic Regression Accuracy: {acc_log_reg:.2%}")
    print(f"🎯 Random Forest Accuracy: {acc_rand_forest:.2%}") # Should be ~88%

    print("\nClassification Report for Random Forest:")
    print(classification_report(y_test, y_pred_rand_forest))


if __name__ == '__main__':
    # Create the dataset file first
    dataset_file = create_and_save_data()
    # Run the training and evaluation process
    train_churn_model(dataset_file)