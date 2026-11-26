"""
=============================================================================
Project: Medical Insurance Premium Cost Prediction
Algorithm: K-Nearest Neighbors (KNN) Regressor
File: train_model.py
Description:
    This script performs:
    1. Dataset loading and comprehensive exploratory analysis
    2. Missing value and duplicate checking
    3. Train-test splitting (80:20 ratio)
    4. Feature scaling using StandardScaler (without data leakage)
    5. Hyperparameter tuning via GridSearchCV for optimal K and distance metrics
    6. Model evaluation (MAE, MSE, RMSE, R² Score)
    7. Visualizations generation for analysis and UI integration
    8. Model and scaler serialization using Joblib
=============================================================================
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Ensure UTF-8 output in Windows consoles
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

# Set plotting style for clean, professional healthcare-themed visuals
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300

DATASET_PATH = "Medicalpremium.csv"
MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"
METRICS_PATH = "metrics.json"
PLOTS_DIR = "plots"

os.makedirs(PLOTS_DIR, exist_ok=True)


def load_and_inspect_data(filepath: str) -> pd.DataFrame:
    """Loads CSV and displays preliminary structural information."""
    print("=" * 70)
    print("STEP 1: LOADING AND INSPECTING DATASET")
    print("=" * 70)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file '{filepath}' was not found.")

    df = pd.read_csv(filepath)
    print(f"Dataset successfully loaded. Shape: {df.shape[0]} rows, {df.shape[1]} columns.")
    
    print("\nColumns and Data Types:")
    print(df.dtypes)
    
    print("\nMissing Values Count per Column:")
    missing = df.isnull().sum()
    print(missing)
    
    duplicates = df.duplicated().sum()
    print(f"\nDuplicate Records Count: {duplicates}")
    
    print("\nBasic Descriptive Statistics:")
    print(df.describe().T[['mean', 'std', 'min', '50%', 'max']])
    
    return df


def generate_visualizations(df: pd.DataFrame, X_test, y_test, y_pred, model, feature_names):
    """Generates and saves exploratory and evaluation plots."""
    print("\n" + "=" * 70)
    print("STEP 5: GENERATING DATA VISUALIZATIONS")
    print("=" * 70)
    
    # 1. Age Distribution Plot
    plt.figure(figsize=(8, 5))
    sns.histplot(df['Age'], kde=True, color='#0284c7', bins=20, edgecolor='white', linewidth=1.2)
    plt.title('Age Distribution of Insured Individuals', fontsize=14, fontweight='bold', pad=12, color='#0f172a')
    plt.xlabel('Age (Years)', fontsize=11, labelpad=8)
    plt.ylabel('Frequency', fontsize=11, labelpad=8)
    plt.tight_layout()
    age_dist_path = os.path.join(PLOTS_DIR, 'age_distribution.png')
    plt.savefig(age_dist_path, dpi=300)
    plt.close()
    print(f" Saved: {age_dist_path}")

    # 2. Premium Price Distribution Plot
    plt.figure(figsize=(8, 5))
    sns.histplot(df['PremiumPrice'], kde=True, color='#0ea5e9', bins=20, edgecolor='white', linewidth=1.2)
    plt.axvline(df['PremiumPrice'].mean(), color='#e11d48', linestyle='--', linewidth=2, label=f"Mean: Rs. {df['PremiumPrice'].mean():,.0f}")
    plt.axvline(df['PremiumPrice'].median(), color='#16a34a', linestyle=':', linewidth=2, label=f"Median: Rs. {df['PremiumPrice'].median():,.0f}")
    plt.title('Medical Insurance Premium Price Distribution', fontsize=14, fontweight='bold', pad=12, color='#0f172a')
    plt.xlabel('Premium Price (INR / Rs.)', fontsize=11, labelpad=8)
    plt.ylabel('Frequency', fontsize=11, labelpad=8)
    plt.legend()
    plt.tight_layout()
    prem_dist_path = os.path.join(PLOTS_DIR, 'premium_distribution.png')
    plt.savefig(prem_dist_path, dpi=300)
    plt.close()
    print(f" Saved: {prem_dist_path}")

    # 3. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    corr = df.corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='Blues', linewidths=0.5, cbar_kws={"shrink": 0.8}, square=True)
    plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=15, color='#0f172a')
    plt.tight_layout()
    heatmap_path = os.path.join(PLOTS_DIR, 'correlation_heatmap.png')
    plt.savefig(heatmap_path, dpi=300)
    plt.close()
    print(f" Saved: {heatmap_path}")

    # 4. Actual vs Predicted Premium Price
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.65, color='#0284c7', edgecolors='white', s=70, label='Predicted Points')
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], color='#ef4444', linestyle='--', linewidth=2, label='Perfect Prediction (y = x)')
    plt.title('Actual vs Predicted Insurance Premium Price (Test Set)', fontsize=14, fontweight='bold', pad=12, color='#0f172a')
    plt.xlabel('Actual Premium Price (INR / Rs.)', fontsize=11, labelpad=8)
    plt.ylabel('Predicted Premium Price (INR / Rs.)', fontsize=11, labelpad=8)
    plt.legend()
    plt.tight_layout()
    act_vs_pred_path = os.path.join(PLOTS_DIR, 'actual_vs_predicted.png')
    plt.savefig(act_vs_pred_path, dpi=300)
    plt.close()
    print(f" Saved: {act_vs_pred_path}")
    act_vs_pred_path = os.path.join(PLOTS_DIR, 'actual_vs_predicted.png')
    plt.savefig(act_vs_pred_path, dpi=300)
    plt.close()
    print(f" Saved: {act_vs_pred_path}")

    # 5. Feature Relationship Visualization (Permutation Feature Importance for KNN)
    # Note: K-Nearest Neighbors is a non-parametric distance-based method and has no intrinsic tree-style feature importance.
    # We use Permutation Importance on the test set to reliably quantify each feature's impact on model error.
    perm_importance = permutation_importance(model, X_test, y_test, n_repeats=15, random_state=42, scoring='r2')
    sorted_importances_idx = perm_importance.importances_mean.argsort()
    
    plt.figure(figsize=(9, 6))
    plt.barh(
        range(len(sorted_importances_idx)),
        perm_importance.importances_mean[sorted_importances_idx],
        color='#38bdf8',
        edgecolor='#0284c7',
        align='center'
    )
    plt.yticks(range(len(sorted_importances_idx)), [feature_names[i] for i in sorted_importances_idx])
    plt.title('Feature Impact via Permutation Importance (KNN Test Set)', fontsize=14, fontweight='bold', pad=12, color='#0f172a')
    plt.xlabel('Drop in R² Score when Feature is Permuted', fontsize=11, labelpad=8)
    plt.tight_layout()
    feat_rel_path = os.path.join(PLOTS_DIR, 'feature_importance_relationship.png')
    plt.savefig(feat_rel_path, dpi=300)
    plt.close()
    print(f" Saved: {feat_rel_path}")


def train():
    """Main training, evaluation, and serialization routine."""
    # Step 1: Load and Inspect Dataset
    df = load_and_inspect_data(DATASET_PATH)

    # Step 2: Separate Features (X) and Target (y)
    print("\n" + "=" * 70)
    print("STEP 2: PREPARING FEATURES AND TARGET")
    print("=" * 70)
    target_column = 'PremiumPrice'
    X = df.drop(columns=[target_column])
    y = df[target_column]
    feature_names = list(X.columns)

    print(f"Independent Variables ({len(feature_names)} features): {feature_names}")
    print(f"Target Variable: {target_column}")

    # Step 3: Train-Test Split (80:20 Ratio)
    print("\n" + "=" * 70)
    print("STEP 3: TRAIN-TEST SPLIT (80% Train, 20% Test)")
    print("=" * 70)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set:  {X_test.shape[0]} samples")

    # Step 4: Feature Scaling (StandardScaler)
    # Crucial for distance-based algorithms like KNN to prevent larger magnitude features from dominating.
    # Scaler is fitted ONLY on training data to prevent data leakage.
    print("\n" + "=" * 70)
    print("STEP 4: FEATURE SCALING WITH STANDARDSCALER")
    print("=" * 70)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("StandardScaler successfully fitted on X_train and applied to both train and test splits.")

    # Step 5: Hyperparameter Tuning via GridSearchCV
    print("\n" + "=" * 70)
    print("STEP 5: HYPERPARAMETER TUNING VIA GRIDSEARCHCV")
    print("=" * 70)
    param_grid = {
        'n_neighbors': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 21],
        'weights': ['uniform', 'distance'],
        'p': [1, 2],  # 1 = Manhattan distance, 2 = Euclidean distance
        'metric': ['minkowski']
    }

    knn_base = KNeighborsRegressor()
    grid_search = GridSearchCV(
        estimator=knn_base,
        param_grid=param_grid,
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )

    print("Executing 5-fold cross-validation grid search...")
    grid_search.fit(X_train_scaled, y_train)

    best_params = grid_search.best_params_
    best_k = best_params['n_neighbors']
    best_weights = best_params['weights']
    best_p = best_params['p']
    dist_name = "Manhattan (L1)" if best_p == 1 else "Euclidean (L2)"

    print(f"\nOptimal Hyperparameters Discovered:")
    print(f"  * Best K (n_neighbors): {best_k}")
    print(f"  * Best Weighting Scheme: {best_weights}")
    print(f"  * Best Distance Metric:  {dist_name} (p={best_p})")

    # Best trained KNN Regressor
    best_model = grid_search.best_estimator_

    # Step 6: Model Evaluation on Test Dataset
    print("\n" + "=" * 70)
    print("STEP 6: MODEL EVALUATION ON UNSEEN TEST DATA")
    print("=" * 70)
    y_pred = best_model.predict(X_test_scaled)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print(f"  * Mean Absolute Error (MAE):       Rs. {mae:,.2f}")
    print(f"  * Mean Squared Error (MSE):        {mse:,.2f}")
    print(f"  * Root Mean Squared Error (RMSE):  Rs. {rmse:,.2f}")
    print(f"  * R-squared Score (R2):            {r2:.4f} ({r2*100:.2f}%)")

    # Step 7: Visualizations
    generate_visualizations(df, X_test_scaled, y_test, y_pred, best_model, feature_names)

    # Step 8: Save Model, Scaler, and Metrics
    print("\n" + "=" * 70)
    print("STEP 7: SERIALIZING ARTIFACTS (MODEL, SCALER, METRICS)")
    print("=" * 70)
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f" Saved trained KNN model to:  {MODEL_PATH}")
    print(f" Saved fitted StandardScaler to: {SCALER_PATH}")

    # Compile evaluation metrics and metadata into JSON for Streamlit frontend
    metrics_summary = {
        "model_name": "K-Nearest Neighbors Regressor",
        "best_hyperparameters": {
            "n_neighbors": int(best_k),
            "weights": str(best_weights),
            "p": int(best_p),
            "metric": "minkowski",
            "distance_type": dist_name
        },
        "evaluation_metrics": {
            "MAE": round(float(mae), 2),
            "MSE": round(float(mse), 2),
            "RMSE": round(float(rmse), 2),
            "R2_Score": round(float(r2), 4)
        },
        "dataset_summary": {
            "total_rows": int(df.shape[0]),
            "total_columns": int(df.shape[1]),
            "train_samples": int(X_train.shape[0]),
            "test_samples": int(X_test.shape[0]),
            "features": feature_names
        }
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_summary, f, indent=4)
    print(f" Saved metrics and configuration to: {METRICS_PATH}")
    print("\n Training and artifact generation completed successfully!")


if __name__ == "__main__":
    train()
