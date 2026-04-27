# src/uplift.py
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from src.preprocessing import load_and_clean_data

def build_t_learner(df):
    """
    Implements a T-Learner (Two-model approach).
    Treatment (T): Having a Long Term Contract (One year or Two year vs Month-to-month).
    Goal: Identify who we should target with long-term contract promotions.
    """
    print("Phase 5: Preparing Data for T-Learner Uplift Model...")
    
    # 1. Define Treatment
    # T=1 (Treated) if Contract is Long Term, T=0 (Control) if Month-to-month
    df['Treatment'] = df['Contract'].apply(lambda x: 0 if x == 'Month-to-month' else 1)
    
    # 2. Extract our components, dropping explicit Contract to prevent data leakage
    df_clean = df.drop(columns=['Contract'])
    
    target_col = 'Churn'
    y = df_clean[target_col].apply(lambda x: 1 if x == 'Yes' else 0)
    T = df_clean['Treatment']
    X = df_clean.drop(columns=[target_col, 'Treatment'])
    
    # 3. Create independent test split to identify new persuadables
    X_train, X_test, y_train, y_test, t_train, t_test = train_test_split(
        X, y, T, test_size=0.2, random_state=42
    )

    # 4. Numerically encode for XGBoost processing natively
    # To keep this modular, we use manual get_dummies and inner alignment
    X_train_encoded = pd.get_dummies(X_train, drop_first=True, dtype=int)
    X_test_encoded = pd.get_dummies(X_test, drop_first=True, dtype=int)
    X_train_encoded, X_test_encoded = X_train_encoded.align(X_test_encoded, join='inner', axis=1)

    print("\nPhase 5: Training Model 0 (Control Group / Month-to-month baseline)...")
    # Model 0 exclusively learns patterns of users who did NOT get the treatment
    idx_control = (t_train == 0)
    model_0 = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    model_0.fit(X_train_encoded.loc[idx_control], y_train.loc[idx_control])
    
    print("Phase 5: Training Model 1 (Treatment Group / Long-term Contract)...")
    # Model 1 exclusively learns patterns of users who DID get the treatment
    idx_treatment = (t_train == 1)
    model_1 = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    model_1.fit(X_train_encoded.loc[idx_treatment], y_train.loc[idx_treatment])
    
    print("\nPhase 5: Predicting Uplift Score for Test Set...")
    # Inference phase: Force both algorithms to predict each test user simultaneously
    prob_control = model_0.predict_proba(X_test_encoded)[:, 1]   # Churn risk if they stay Month-to-Month
    prob_treatment = model_1.predict_proba(X_test_encoded)[:, 1] # Churn risk if we force a Long Term contract
    
    # Uplift = Difference in probability of churn safely eliminated by the treatment!
    uplift_score = prob_control - prob_treatment
    
    uplift_df = pd.DataFrame({
        'user_index': X_test.index,
        'prob_control': prob_control,
        'prob_treatment': prob_treatment,
        'uplift_score': uplift_score
    })
    
    return uplift_df

def categorize_segments(uplift_df, threshold=0.5):
    """
    Splits users into the 4 Uplift Quadrants based on their dual-simulated probability scores.
    These are the ultimate actionable marketing segments.
    """
    conditions = [
        # Base churn risk is HIGH, but treatment effectively LOWERS risk beneath threshold
        (uplift_df['prob_control'] >= threshold) & (uplift_df['prob_treatment'] < threshold),
        
        # Base churn risk is HIGH, and treatment has NO effect (they still churn)
        (uplift_df['prob_control'] >= threshold) & (uplift_df['prob_treatment'] >= threshold),
        
        # Base churn risk is LOW, and treatment keeps it LOW (Loyal regardless)
        (uplift_df['prob_control'] < threshold)  & (uplift_df['prob_treatment'] < threshold),
        
        # Base churn risk is LOW, but treatment aggressively RAISES risk (Backfire/Nagging effect)
        (uplift_df['prob_control'] < threshold)  & (uplift_df['prob_treatment'] >= threshold)
    ]
    
    choices = ['Persuadable', 'Lost Cause', 'Sure Thing', 'Sleeping Dog']
    uplift_df['segment'] = np.select(conditions, choices, default='Unknown')
    return uplift_df

def main():
    df = load_and_clean_data()
    
    # 1. Build Learner Models
    uplift_df = build_t_learner(df)
    
    # 2. Extract Business Segments
    uplift_df = categorize_segments(uplift_df, threshold=0.5)
    
    print("\n--- Marketing Uplift Quadrant Distribution ---")
    print(uplift_df['segment'].value_counts())
    
    # 3. Export exactly what the business teams need to target promotions
    persuadable_segment = uplift_df[uplift_df['segment'] == 'Persuadable']['user_index'].tolist()
    
    print(f"\nTotal 'Persuadable' Customers Isolated: {len(persuadable_segment)}")
    print(f"Sample Targets (User IDs): {persuadable_segment[:15]}")
    
    print("\nPhase 5 execution complete! Uplift modeling deployed successfully.")

if __name__ == "__main__":
    main()
