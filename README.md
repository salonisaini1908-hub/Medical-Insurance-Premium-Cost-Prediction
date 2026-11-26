# 🩺 Medical Insurance Premium Cost Prediction (KNN Regression)

An end-to-end Machine Learning web application designed to predict the estimated annual **Medical Insurance Premium Cost (in Indian Rupees ₹)** of an individual based on their age, physical metrics, chronic medical conditions, oncological family history, and surgical records.

The core regression model is powered exclusively by the **K-Nearest Neighbors (KNN)** algorithm from Scikit-Learn, optimized via 5-Fold Grid Search Cross-Validation (`GridSearchCV`).

---

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Tech Stack](#-tech-stack)
- [Dataset Description](#-dataset-description)
- [Machine Learning Architecture](#-machine-learning-architecture)
  - [Preprocessing & Feature Scaling](#1-preprocessing--feature-scaling)
  - [Train-Test Splitting](#2-train-test-splitting)
  - [Hyperparameter Optimization](#3-hyperparameter-optimization-via-gridsearchcv)
  - [Model Evaluation Metrics](#4-model-evaluation-metrics)
- [Visualizations & Feature Analysis](#-visualizations--feature-analysis)
- [Streamlit Web Application](#-streamlit-web-application)
- [Project Directory Structure](#-project-directory-structure)
- [Installation & Local Setup](#-installation--local-setup)
- [Screenshots & Application Previews](#-application-previews)

---

## 🌟 Project Overview
Accurate actuarial underwriting is critical for insurance providers and transparent pricing is vital for policyholders. This application allows insurance agents, healthcare actuaries, and prospective policyholders to input real-world physiological and medical attributes and receive an instant, evidence-based insurance premium prediction in Indian Rupees (₹).

### Key Highlights
- **Strictly KNN-Driven:** Implements `KNeighborsRegressor` as the primary machine learning algorithm without resorting to tree ensembles.
- **Zero Data Leakage:** Preprocessing and scaling via `StandardScaler` are fitted exclusively on the training set and subsequently applied to test and user inputs.
- **Healthcare UI / Dashboard:** Designed with a modern, responsive white-and-light-blue healthcare theme, clean metric cards, and intuitive input forms.
- **Explainable Health Insights:** Provides dynamic Body Mass Index (BMI) calculations and highlights potential actuarial risk factors.

---

## 💻 Tech Stack
- **Programming Language:** Python 3.12+
- **Data Manipulation & Analysis:** Pandas, NumPy
- **Machine Learning & Preprocessing:** Scikit-learn (`KNeighborsRegressor`, `GridSearchCV`, `StandardScaler`, `train_test_split`)
- **Data Visualization:** Matplotlib, Seaborn
- **Web Application Framework:** Streamlit
- **Model Persistence:** Joblib

---

## 📊 Dataset Description
The model is trained on the real dataset `Medicalpremium.csv` containing 986 patient records with 10 predictive health features and 1 continuous target variable:

| Feature Column | Type | Description | Values / Range |
| :--- | :--- | :--- | :--- |
| `Age` | Numerical | Age of the individual in years | 18 – 66 years |
| `Diabetes` | Binary | Presence of diagnosed diabetes | `0` = No, `1` = Yes |
| `BloodPressureProblems` | Binary | Presence of hypertension / blood pressure issues | `0` = No, `1` = Yes |
| `AnyTransplants` | Binary | History of major organ transplant surgeries | `0` = No, `1` = Yes |
| `AnyChronicDiseases` | Binary | Presence of chronic conditions (asthma, thyroid, etc.) | `0` = No, `1` = Yes |
| `Height` | Numerical | Height in centimeters | 145 – 188 cm |
| `Weight` | Numerical | Weight in kilograms | 51 – 132 kg |
| `KnownAllergies` | Binary | Documented food or pharmacological allergies | `0` = No, `1` = Yes |
| `HistoryOfCancerInFamily` | Binary | Hereditary family history of oncology/cancer | `0` = No, `1` = Yes |
| `NumberOfMajorSurgeries` | Numerical | Total count of major surgeries previously undergone | 0 – 3 surgeries |
| **`PremiumPrice`** | **Target (Numerical)** | **Annual medical insurance premium cost** | **₹15,000 – ₹40,000** |

---

## 🧠 Machine Learning Architecture

### 1. Preprocessing & Feature Scaling
Because K-Nearest Neighbors calculates distances (e.g. Euclidean or Manhattan metrics) across multi-dimensional feature space, unscaled features with larger numerical scales (such as Height in cm or Weight in kg) would overshadow binary indicators (0 or 1 for Transplants or Chronic Diseases).
- **Transformation:** `StandardScaler` standardizes each feature to have a mean of 0 ($\mu = 0$) and standard deviation of 1 ($\sigma = 1$).
- **Integrity:** `scaler.fit(X_train)` is executed strictly on the training set to prevent data leakage. The same scaler transforms `X_test` and any new inputs in `app.py`.

### 2. Train-Test Splitting
The dataset is partitioned into an **80% training set** and a **20% hold-out test set** using a fixed `random_state=42` for reproducibility.

### 3. Hyperparameter Optimization via `GridSearchCV`
We conduct an exhaustive 5-fold cross-validation grid search to tune the following hyperparameters:
- `n_neighbors`: `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 21]`
- `weights`: `['uniform', 'distance']` (whether closer neighbors have higher voting weight)
- `p`: `[1, 2]` (`1` = Manhattan distance $L_1$, `2` = Euclidean distance $L_2$)
- `metric`: `['minkowski']`

### 4. Model Evaluation Metrics
The model is rigorously evaluated on unseen holdout test data using four standard regression metrics:
- **Mean Absolute Error (MAE):** Average magnitude of prediction errors in rupees.
- **Mean Squared Error (MSE):** Average of squared differences.
- **Root Mean Squared Error (RMSE):** Square root of MSE, penalizing severe outlier mispredictions.
- **R-squared Score ($R^2$):** Proportion of variance in insurance premium explained by the model.

---

## 📈 Visualizations & Feature Analysis
The project generates diagnostic and exploratory visualizations saved to the `plots/` directory and displayed in the web dashboard:
1. **Age Distribution:** Distribution histogram and Kernel Density Estimation (KDE) of customer ages.
2. **Premium Price Distribution:** Distribution of policy costs highlighting mean and median values.
3. **Correlation Heatmap:** Complete Pearson correlation matrix of all clinical factors.
4. **Actual vs. Predicted Plot:** Scatter visualization comparing actual test prices against KNN predictions relative to the optimal $y = x$ trajectory.
5. **Permutation Feature Importance:** Measures the drop in test $R^2$ when each feature is permuted, highlighting the impact of transplants, age, chronic illness, and cancer history.

> **Note on Feature Importance:** KNN is a non-parametric, distance-based algorithm without inherent tree split metrics. Permutation Importance provides a scientifically sound, model-agnostic measure of feature relevance.

---

## 🖥️ Streamlit Web Application

The frontend application (`app.py`) includes 4 dedicated pages accessible via the sidebar navigation:

### A. 🏠 Home Page
- Project introduction and actuarial motivation.
- Mathematical explanation of the KNN regression algorithm, distance equations, and the importance of feature scaling.
- Live quick-stat cards showing model readiness and accuracy.

### B. 🔮 Predict Premium Page
- Intuitive, categorized input form for patient demographics, chronic ailments, and surgical history.
- Real-time BMI calculation with color-coded classification (Normal, Overweight, Obese).
- **"Predict Premium"** button that invokes the standardized preprocessing pipeline and loaded KNN model.
- Prominent result display card presenting the estimated premium in Indian Rupees (`₹`).
- Automated actuarial risk factor audit highlighting key cost drivers.

### C. 📊 Model Performance Page
- Dedicated metric cards for MAE, RMSE, MSE, and $R^2$.
- Best hyperparameter display badge ($K$, weights, distance metric).
- Diagnostic plots: Actual vs Predicted Scatter and Permutation Feature Importance.

### D. 📁 Dataset Overview Page
- High-level dataset summary (dimensions, memory, missing value count).
- Interactive 5-row preview and full descriptive statistical summary table (`describe()`).
- Embedded interactive plots for exploratory data analysis.

---

## 📂 Project Directory Structure

```text
├── Medicalpremium.csv      # Original medical insurance dataset (986 rows)
├── app.py                  # Streamlit frontend multi-page web application
├── train_model.py          # Data preprocessing, tuning, training & evaluation script
├── model.pkl               # Serialized trained KNN Regressor model
├── scaler.pkl              # Serialized fitted StandardScaler
├── metrics.json            # Model evaluation metrics and hyperparameter metadata
├── requirements.txt        # Python package dependencies
├── README.md               # Comprehensive project documentation
└── plots/                  # Generated diagnostic and exploratory charts
    ├── age_distribution.png
    ├── premium_distribution.png
    ├── correlation_heatmap.png
    ├── actual_vs_predicted.png
    └── feature_importance_relationship.png
```

---

## 🚀 Installation & Local Setup

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12 installed on your system.
- Git (optional, for cloning).

### 2. Clone or Navigate to the Project Directory
```bash
cd "path/to/Medical Insurance Premium Cost Prediction"
```

### 3. Create and Activate a Virtual Environment
- **On Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
- **On macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Train the Model & Generate Artifacts
Run the training script to perform data preprocessing, 5-fold grid search, model evaluation, and plot generation:
```bash
python train_model.py
```
*This command creates `model.pkl`, `scaler.pkl`, `metrics.json`, and all visual diagnostic charts.*

### 6. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
The application will automatically open in your default browser at:
```text
Local URL: http://localhost:8501
```

---

## 👥 Author & Acknowledgments
- **Project Name:** Medical Insurance Premium Cost Prediction
- **Algorithm:** K-Nearest Neighbors (KNN) Regressor
- Built for Machine Learning & Actuarial Data Science.
