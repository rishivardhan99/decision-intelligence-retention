import pandas as pd
import numpy as np

def calculate_customer_value(row, time_horizon_months=12):
    """
    Calculates the expected revenue from a customer over a given time horizon.
    """
    return row['MonthlyCharges'] * time_horizon_months

def calculate_intervention_cost(intervention_dict, time_horizon_months=12):
    """
    Calculates the cost of the applied intervention per user over the time horizon.
    Example: If intervention is {"MonthlyCharges": -15}, cost is 15 * 12 = $180.
    """
    cost = 0
    # If we are giving a discount, that translates to a direct cost
    if "MonthlyCharges" in intervention_dict and intervention_dict["MonthlyCharges"] < 0:
        cost += abs(intervention_dict["MonthlyCharges"]) * time_horizon_months
    
    # Optional: You can add fixed costs for other interventions here
    # e.g., if "InternetService" == "Fiber optic", add a $50 hardware installation cost
    
    return cost

def compute_campaign_roi(uplift_df, original_df, intervention_dict, time_horizon_months=12):
    """
    Calculates the financial ROI of targeting the 'Persuadable' segment.
    """
    print("\n--- Upgraded Phase 2: Calculating Campaign ROI ---")
    
    # Merge original customer data (to get MonthlyCharges) with uplift predictions
    merged_df = uplift_df.join(original_df[['MonthlyCharges']])
    
    # Filter to only the segment we intend to target (the Persuadables)
    target_segment = merged_df[merged_df['segment'] == 'Persuadable'].copy()
    
    if target_segment.empty:
        print("No persuadable customers found. ROI is 0.")
        return 0, 0, 0, target_segment
        
    # 1. Calculate Base LTV saved (Revenue if they DO NOT churn over the time horizon)
    target_segment['expected_revenue_saved'] = target_segment.apply(
        lambda x: calculate_customer_value(x, time_horizon_months), axis=1
    )
    
    # 2. Adjust by the actual probability that the intervention works (Uplift Score)
    # If uplift is 0.4 (40% absolute reduction in churn risk), we probabilistically save 40% of the LTV.
    target_segment['probabilistic_revenue_saved'] = target_segment['expected_revenue_saved'] * target_segment['uplift_score']
    
    # 3. Calculate Cost of the intervention per user
    per_user_cost = calculate_intervention_cost(intervention_dict, time_horizon_months)
    target_segment['intervention_cost'] = per_user_cost
    
    # 4. Calculate Net Profit per user
    target_segment['net_profit'] = target_segment['probabilistic_revenue_saved'] - target_segment['intervention_cost']
    
    # Total Campaign Metrics
    total_cost = target_segment['intervention_cost'].sum()
    total_revenue_saved = target_segment['probabilistic_revenue_saved'].sum()
    total_net_profit = target_segment['net_profit'].sum()
    
    roi_percentage = (total_net_profit / total_cost * 100) if total_cost > 0 else 0
    
    print(f"Total Target Audience: {len(target_segment)} users")
    print(f"Total Campaign Cost: ${total_cost:,.2f}")
    print(f"Total Probabilistic Revenue Saved: ${total_revenue_saved:,.2f}")
    print(f"Total Net Profit: ${total_net_profit:,.2f}")
    print(f"Campaign ROI: {roi_percentage:.2f}%")
    
    return total_cost, total_revenue_saved, total_net_profit, target_segment

if __name__ == "__main__":
    from src.preprocessing import load_and_clean_data
    from src.uplift import build_t_learner, categorize_segments
    
    # Quick standalone test
    df = load_and_clean_data()
    uplift = categorize_segments(build_t_learner(df))
    sample_intervention = {"Contract": "Two year", "MonthlyCharges": -15}
    
    compute_campaign_roi(uplift, df, sample_intervention)