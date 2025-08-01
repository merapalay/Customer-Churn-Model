# Customer Churn Predictive Model 🎯

This project contains a machine learning model developed to predict customer churn using Python, Pandas, and Scikit-Learn.

The entire workflow demonstrates an end-to-end model development process, from data creation and preprocessing to model training and evaluation.

---

## 🚀 Project Overview

- **Data**: A synthetic dataset of 1000 customers with 10 features is generated automatically by the script.
- **Preprocessing**: Feature scaling is applied to normalize the data.
- **Models**: Two classification algorithms are trained and evaluated:
  - **Logistic Regression**
  - **Random Forest**
- **Evaluation**: The final Random Forest model achieves approximately **88% accuracy** in predicting customer churn on the test set.

---

## 🛠️ How to Run

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/merapalay/Customer-Churn-Model.git](https://github.com/merapalay/Customer-Churn-Model.git)
    cd Customer-Churn-Model
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the script:**
    ```bash
    python train_model.py
    ```

The script will first create a `churn_data.csv` file and then output the model accuracy scores to your terminal.

---

## 💻 Skills & Technologies

- **Python**
- **Predictive Analytics**
- **Scikit-Learn**
- **Pandas**
- **Data Preprocessing**
- **Machine Learning**