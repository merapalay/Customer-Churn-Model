# Customer Churn Command-Line Predictor 🤖

This project provides a machine learning model packaged as a simple, cross-platform command-line tool to predict customer churn. The model was developed using Python and Scikit-Learn and achieves **88% accuracy**.

The tool is designed for easy installation and use on Windows, macOS, and Linux without needing to interact with the source code directly.

## 🚀 Quick Start: Installation & Usage

Follow these steps to install and use the churn predictor on your local machine.

### 1. Clone the Repository

Open your terminal (Command Prompt, PowerShell, or Bash) and clone this repository:

```bash
git clone [https://github.com/YOUR_USERNAME/Customer-Churn-Model.git](https://github.com/YOUR_USERNAME/Customer-Churn-Model.git)
cd Customer-Churn-Model
2. Install the Tool
The repository includes a pre-built package. Install it using pip. This command automatically sets up the predict_churn tool on your system.

Bash

pip install dist/churn_predictor-0.1.0-py3-none-any.whl
3. Run a Prediction
You can now use the predict_churn command from any terminal window. You must provide a value for all 10 features of the customer.

Example Command:

Bash

predict_churn --feature_0 1.5 --feature_1 -0.8 --feature_2 0.5 --feature_3 2.1 --feature_4 -0.1 --feature_5 0.9 --feature_6 1.2 --feature_7 0.3 --feature_8 -1.4 --feature_9 0.0
Example Output:

--- Churn Prediction Result ---
  Prediction: Churn
  Confidence: 83.00%
-----------------------------
🛠️ For Developers: Building From Source
If you want to modify the code or retrain the model, follow these steps.

Retraining the Model
To retrain the model with new data or different parameters, modify and run the train.py script:

Bash

python src/churn_predictor/train.py
This will overwrite the model and scaler files in the src/churn_predictor/assets directory.

Rebuilding the Package
To package your changes into a new .whl file:

Install build tools:

Bash

pip install build
Build the package:

Bash

python -m build
This will generate a new .whl file in the dist/ folder.
```
