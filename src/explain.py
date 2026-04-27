# src/explain.py
import shap
import pandas as pd
import numpy as np
from src.model import run_pipeline

def explain_global(model, X_train):
    """Calculates global SHAP values and summarizes overall feature importance."""
    print("\nPhase 2: Calculating Global SHAP values (TreeExplainer)...")
    
    # Note: SHAP 0.44+ works well with XGBoost. We use TreeExplainer as it's optimized.
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train)
    
    # Calculate mean absolute SHAP values for global importance
    mean_shap_values = np.abs(shap_values).mean(axis=0)
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': mean_shap_values
    }).sort_values(by='importance', ascending=False)
    
    print("Top 5 most important features globally:")
    print(feature_importance.head(5))
    
    return explainer, shap_values, feature_importance

def explain_local(explainer, X, index=0):
    """Calculates local SHAP explanations for a single user."""
    print(f"\nPhase 2: Calculating Local SHAP values for user at index {index}...")
    user_data = X.iloc[[index]]
    
    # Calculate SHAP values for just this user
    user_shap = explainer.shap_values(user_data)
    
    # The expected value represents the average log-odds across the training set
    print(f"Base value (Expected output/background): {explainer.expected_value}")
    
    # Extract the values carefully to ensure we get a 1D array
    # Depending on SHAP version, shap_values might be a list of arrays for binary class
    if isinstance(user_shap, list):
        contribution = user_shap[1][0] # Get positive class
    else:
        contribution = user_shap[0]
        
    # Show the top impacts for this specific user
    user_importance = pd.DataFrame({
        'feature': X.columns,
        'feature_value': user_data.iloc[0].values,
        'shap_contribution': contribution
    })
    
    # Sort by absolute contribution to see what pushed them most towards or away from churn
    user_importance['abs_contribution'] = np.abs(user_importance['shap_contribution'])
    user_importance = user_importance.sort_values(by='abs_contribution', ascending=False).drop(columns=['abs_contribution'])
    
    print("Top 5 contributing features for this user:")
    print(user_importance.head(5))
    return user_importance

def main():
    # Load models and data from Phase 1
    # In a real production system, models/data would be loaded from disk/registry.
    # For now, we rerun our training pipeline to fetch them instantly.
    df, X_train, X_test, y_train, y_test, preprocessor, feature_names, lr_model, xgb_model = run_pipeline()
    
    # 1. Global Explainability
    explainer, global_shap, feat_importance = explain_global(xgb_model, X_train)
    
    # 2. Local Explainability
    # Explain the first user in the test set
    explain_local(explainer, X_test, index=0)
    
    print("\nPhase 2 execution complete! SHAP global and local explanations generated.")

if __name__ == "__main__":
    main()
