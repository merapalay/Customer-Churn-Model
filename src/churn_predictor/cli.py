import argparse
import pandas as pd
from churn_predictor.predict import make_prediction


def main():
    """Main function for the command-line interface."""
    parser = argparse.ArgumentParser(
        description="Predict customer churn from feature inputs. Provide 10 feature values."
    )

    # Dynamically add arguments for all 10 features
    for i in range(10):
        parser.add_argument(
            f"--feature_{i}", type=float, required=True, help=f"Value for feature {i}"
        )

    args = parser.parse_args()

    # Create a DataFrame from the command-line inputs
    input_data = {key: [value] for key, value in vars(args).items()}
    input_df = pd.DataFrame(input_data)

    # Get the prediction result
    try:
        result = make_prediction(input_df)

        # Print the result in a user-friendly format
        print("\n--- Churn Prediction Result ---")
        print(f"  Prediction: {result['prediction']}")
        print(f"  Confidence: {result['confidence']}")
        print("-----------------------------\n")

    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()
