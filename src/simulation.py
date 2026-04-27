import pandas as pd
from src.model import run_pipeline

def apply_interventions(raw_user, intervention_dict):
    """
    Applies the specified interventions to a raw user feature vector.
    """
    simulated_user = raw_user.copy()
    
    for feature, intervention_value in intervention_dict.items():
        # Handle encoded names passed by accident (e.g. Contract_One year)
        if feature not in simulated_user.columns and '_' in feature:
            base_feat, val_feat = feature.split('_', 1)
            if base_feat in simulated_user.columns:
                simulated_user[base_feat] = val_feat
            continue
            
        if feature not in simulated_user.columns:
            continue
            
        # Additive if numeric, replacement if categorical/string
        if pd.api.types.is_numeric_dtype(simulated_user[feature]) and isinstance(intervention_value, (int, float)):
            simulated_user[feature] += intervention_value
            # Prevent illogical negative values for financial features
            if simulated_user[feature].iloc[0] < 0:
                simulated_user[feature] = 0
        else:
            simulated_user[feature] = intervention_value
            
    return simulated_user

def simulate_churn_impact(user_index, df, preprocessor, model, intervention_dict, verbose=True):
    """
    Simulates the consequence of an intervention on a user's churn likelihood.
    Processes the modified raw features back through the scaling/encoding pipeline seamlessly.
    """
    # 1. Fetch raw user state
    raw_user = df.loc[[user_index]].drop(columns=['Churn'])
    
    # 2. Compute Baseline Probability
    X_before = preprocessor.transform(raw_user)
    X_before_df = pd.DataFrame(X_before, columns=model.feature_names_in_)
    prob_before = model.predict_proba(X_before_df)[0, 1]
    
    # 3. Apply Intervention
    simulated_user = apply_interventions(raw_user, intervention_dict)
    
    # 4. Compute Simulated Probability
    X_after = preprocessor.transform(simulated_user)
    X_after_df = pd.DataFrame(X_after, columns=model.feature_names_in_)
    prob_after = model.predict_proba(X_after_df)[0, 1]
    
    impact = prob_after - prob_before
    
    if verbose:
        print(f"\n--- Simulation Results for User {user_index} ---")
        print(f"Intervention: {intervention_dict}")
        print(f"Churn Probability (Before): {prob_before:.4f}")
        print(f"Churn Probability (After):  {prob_after:.4f}")
        print(f"Absolute Impact on Churn:   {impact:+.4f}")
    
    return {
        "user_index": user_index,
        "prob_before": float(prob_before),
        "prob_after": float(prob_after),
        "impact": float(impact),
        "raw_user_before": raw_user.to_dict('records')[0],
        "raw_user_after": simulated_user.to_dict('records')[0]
    }

def main():
    print("Phase 3: Starting Intervention Modeler")
    df, X_train, X_test, y_train, y_test, preprocessor, feature_names, lr_model, xgb_model = run_pipeline()
    
    # Pick the first user in our test set as an example
    user_idx = X_test.index[0]
    
    # Scenario A: Offer a $15 discount
    intervention_a = {"MonthlyCharges": -15}
    simulate_churn_impact(user_idx, df, preprocessor, xgb_model, intervention_a)
    
    # Scenario B: Upgrade contract to "Two year" + $15 discount
    intervention_b = {"MonthlyCharges": -15, "Contract": "Two year"}
    simulate_churn_impact(user_idx, df, preprocessor, xgb_model, intervention_b)
    
    # Scenario C: Switch to Fiber optic (maybe worse historically!)
    intervention_c = {"InternetService": "Fiber optic"}
    simulate_churn_impact(user_idx, df, preprocessor, xgb_model, intervention_c)

    print("\nPhase 3 execution complete! Intervention simulations calculated successfully.")

if __name__ == "__main__":
    main()
