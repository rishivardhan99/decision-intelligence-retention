# src/causal.py
import pandas as pd
from dowhy import CausalModel
from src.preprocessing import load_and_clean_data
import warnings
warnings.filterwarnings("ignore")

def analyze_binary_treatment(df_encoded, common_causes):
    print("\n--- Model 1: Binary Treatment (Contract: Month-to-month) ---")
    model = CausalModel(
        data=df_encoded,
        treatment='Treatment_MonthToMonth',
        outcome='Churn',
        common_causes=common_causes
    )
    
    # Identify and estimate
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.linear_regression"
    )
    
    print(f"Causal Estimate (ATE) of Month-to-month Contract on Churn: {estimate.value:.4f}")
    print(f"Interpretation: Having a Month-to-month contract changes churn likelihood by {estimate.value * 100:+.2f}%")
    return estimate

def analyze_continuous_treatment(df_encoded, common_causes):
    print("\n--- Model 2: Continuous Treatment (MonthlyCharges) ---")
    # For MonthlyCharges, the treatment is naturally numeric
    # We must remove it from common causes
    cc_for_charges = [c for c in common_causes if c != 'MonthlyCharges' and c != 'Treatment_MonthToMonth']
    
    model = CausalModel(
        data=df_encoded,
        treatment='MonthlyCharges',
        outcome='Churn',
        common_causes=cc_for_charges
    )
    
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.linear_regression"
    )
    
    print(f"Causal Estimate (ATE) of a $1 increase in MonthlyCharges on Churn: {estimate.value:.6f}")
    print(f"Interpretation: For every $10 increase, churn likelihood changes by {(estimate.value * 10) * 100:+.2f}%")
    return estimate

def run_causal_analysis():
    print("Phase 4: Loading data for Causal Inference...")
    df = load_and_clean_data()
    
    # 1. Prepare data for DoWhy
    # Map Churn to 0/1 integers
    df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)
    
    # Define binary treatment: 1 if Month-to-month, 0 otherwise
    df['Treatment_MonthToMonth'] = df['Contract'].apply(lambda x: 1 if x == 'Month-to-month' else 0)
    
    # Dummy encode the rest of the categoricals so dowhy linear estimators work flawlessly
    df_encoded = pd.get_dummies(df.drop(columns=['Contract']), drop_first=True, dtype=int)
    
    # Collect all confounders (common causes)
    common_causes = [col for col in df_encoded.columns if col not in ['Churn', 'Treatment_MonthToMonth']]
    
    print("Phase 4: Calculating Average Treatment Effects (ATE)...")
    
    est1 = analyze_binary_treatment(df_encoded, common_causes)
    est2 = analyze_continuous_treatment(df_encoded, common_causes)
    
    return est1, est2

def main():
    run_causal_analysis()
    print("\nPhase 4 execution complete! Causal Inference estimates calculated successfully.")

if __name__ == "__main__":
    main()
