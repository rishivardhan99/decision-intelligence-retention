import pandas as pd

def rank_users_by_profitability(roi_df):
    """
    Sorts the target segment from highest expected net profit to lowest.
    Ensures we only target users where the intervention is actually profitable.
    """
    # Filter out any users where the net profit is negative
    # (e.g., the cost of the discount is higher than the probabilistically saved LTV)
    profitable_users = roi_df[roi_df['net_profit'] > 0].copy()
    
    # Sort descending by net profit
    ranked_users = profitable_users.sort_values(by='net_profit', ascending=False)
    
    return ranked_users

def optimize_budget_allocation(ranked_df, max_budget):
    """
    Greedy algorithm to allocate a strict marketing budget to the highest ROI users.
    Stops adding users when the budget limit is reached.
    """
    print(f"\n--- Upgraded Phase 3: Optimizing Budget Allocation (Max Budget: ${max_budget:,.2f}) ---")
    
    selected_users = []
    current_spend = 0
    total_expected_profit = 0
    total_revenue_saved = 0
    
    for index, row in ranked_df.iterrows():
        # Check if adding this user exceeds our budget
        if current_spend + row['intervention_cost'] <= max_budget:
            selected_users.append(row)
            current_spend += row['intervention_cost']
            total_expected_profit += row['net_profit']
            total_revenue_saved += row['probabilistic_revenue_saved']
        else:
            # Since users are ranked, if we can't afford this one, 
            # we might afford a cheaper one down the line, but for simplicity
            # in standard interventions (where costs are usually uniform), we break.
            break 
            
    optimized_df = pd.DataFrame(selected_users)
    
    if optimized_df.empty:
        print("Budget is too low to target any profitable users.")
        return optimized_df, 0, 0, 0
    
    actual_roi = (total_expected_profit / current_spend * 100) if current_spend > 0 else 0
    
    print(f"Users Targeted: {len(optimized_df)} (out of {len(ranked_df)} profitable candidates)")
    print(f"Budget Utilized: ${current_spend:,.2f} / ${max_budget:,.2f}")
    print(f"Expected Net Profit: ${total_expected_profit:,.2f}")
    print(f"Optimized Campaign ROI: {actual_roi:.2f}%")
    
    return optimized_df, current_spend, total_expected_profit, actual_roi

if __name__ == "__main__":
    from src.preprocessing import load_and_clean_data
    from src.uplift import build_t_learner, categorize_segments
    from src.roi import compute_campaign_roi
    
    # Standalone Test
    df = load_and_clean_data()
    uplift = categorize_segments(build_t_learner(df))
    sample_intervention = {"Contract": "Two year", "MonthlyCharges": -15}
    
    # Get the ROI dataframe from Phase 2
    total_cost, rev_saved, net_profit, roi_df = compute_campaign_roi(uplift, df, sample_intervention)
    
    # Test Optimization with a restricted budget of $1,000
    ranked_users = rank_users_by_profitability(roi_df)
    optimized_plan, spent, profit, roi = optimize_budget_allocation(ranked_users, max_budget=1000)