import pandas as pd
from dowhy import CausalModel
import warnings
warnings.filterwarnings("ignore")

def define_causal_assumptions():
    """
    Documents the Directed Acyclic Graph (DAG) assumptions for the system.
    In a real production environment, this is built alongside domain experts.
    """
    dag_explanation = """
    --- Causal Assumptions (DAG) ---
    [Treatment]: Month-to-month Contract OR Monthly Charges
    [Outcome]: Churn
    
    [Confounders (Common Causes)]: 
    Variables like 'InternetService', 'PaperlessBilling', 'SeniorCitizen', 
    and 'Dependents' likely influence BOTH the contract chosen AND the likelihood to churn. 
    We must block these backdoor paths to find the true causal effect.
    """
    print(dag_explanation)

def run_sensitivity_analysis(model, identified_estimand, estimate):
    """
    Subjects the causal estimate to rigorous stress tests to prove its validity.
    If the estimate survives these refuters, the causal claim is highly robust.
    """
    print("\n--- Running Sensitivity Analysis (Refuters) ---")
    
    # 1. Random Common Cause Refuter
    # If we add a completely random hidden variable, the causal effect shouldn't change.
    print("Test 1: Adding a Random Common Cause...")
    res_random = model.refute_estimate(
        identified_estimand, estimate, method_name="random_common_cause"
    )
    print(f"Result: Original effect {estimate.value:.4f} vs New effect {res_random.new_effect:.4f}")
    
    # 2. Placebo Treatment Refuter
    # If we randomly shuffle the "Treatment" across users, the causal effect should drop to exactly 0.
    print("\nTest 2: Assigning a Placebo Treatment...")
    res_placebo = model.refute_estimate(
        identified_estimand, estimate, method_name="placebo_treatment_refuter"
    )
    print(f"Result: New effect dropped to {res_placebo.new_effect:.4f} (Should be near 0)")

def analyze_binary_treatment(df_encoded, common_causes):
    print("\n--- Model 1: Binary Treatment (Contract: Month-to-month) ---")
    model = CausalModel(
        data=df_encoded,
        treatment='Treatment_MonthToMonth',
        outcome='Churn',
        common_causes=common_causes
    )
    
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.linear_regression"
    )
    
    print(f"Causal Estimate (ATE): Having a Month-to-month contract changes churn likelihood by {estimate.value * 100:+.2f}%")
    
    # Run rigorous stress testing on this estimate
    run_sensitivity_analysis(model, identified_estimand, estimate)
    return estimate

def run_causal_analysis(df_clean):
    """
    Main execution function for the causal layer.
    Expects a pre-cleaned dataframe (no NaNs, TotalCharges fixed).
    """
    print("Phase 4: Compiling Mathematical Causal Graphs...")
    define_causal_assumptions()
    
    # Map Churn to 0/1 integers
    df = df_clean.copy()
    df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)
    
    # Define binary treatment: 1 if Month-to-month, 0 otherwise
    df['Treatment_MonthToMonth'] = df['Contract'].apply(lambda x: 1 if x == 'Month-to-month' else 0)
    
    # Dummy encode the rest of the categoricals
    df_encoded = pd.get_dummies(df.drop(columns=['Contract']), drop_first=True, dtype=int)
    
    # Collect all confounders (common causes)
    common_causes = [col for col in df_encoded.columns if col not in ['Churn', 'Treatment_MonthToMonth', 'MonthlyCharges', 'TotalCharges']]
    
    est1 = analyze_binary_treatment(df_encoded, common_causes)
    
    return est1

if __name__ == "__main__":
    from src.preprocessing import load_and_clean_data
    df_raw = load_and_clean_data()
    run_causal_analysis(df_raw)