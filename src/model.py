# src/model.py
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from src.preprocessing import load_and_clean_data, preprocess_for_training

def train_models(X_train, y_train):
    """Trains the baseline Logistic Regression and the main XGBoost model."""
    print("Training Logistic Regression (Baseline)...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)

    print("Training XGBClassifier (Main)...")
    xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb_model.fit(X_train, y_train)
    
    return lr_model, xgb_model

def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Evaluates the model and prints accuracy, AUC, and classification report."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    
    print(f"\n--- {model_name} Evaluation ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("-" * 40)
    
    return y_prob

def run_pipeline():
    """Executes Phase 1 data loading, preprocessing, and model training."""
    print("Phase 1: Loading and Cleaning Data...")
    df = load_and_clean_data()
    
    print("Phase 1: Preprocessing Data...")
    X_train, X_test, y_train, y_test, preprocessor, feature_names = preprocess_for_training(df)
    
    print("Phase 1: Training Models...")
    lr_model, xgb_model = train_models(X_train, y_train)
    
    print("\nPhase 1: Evaluating Models...")
    evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    xgb_prob = evaluate_model(xgb_model, X_test, y_test, "XGBoost Classifier")
    
    return df, X_train, X_test, y_train, y_test, preprocessor, feature_names, lr_model, xgb_model

def main():
    run_pipeline()
    print("\nPhase 1 execution complete! Churn probabilities calculated successfully.")

if __name__ == "__main__":
    main()
