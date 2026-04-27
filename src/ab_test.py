import numpy as np
import scipy.stats as stats
import pandas as pd

def calculate_required_sample_size(baseline_rate, mde, power=0.80, alpha=0.05):
    """
    Calculates the required sample size per group for a two-tailed A/B test.
    baseline_rate: Expected churn rate without intervention.
    mde: Minimum Detectable Effect (how much we expect the intervention to reduce churn).
    """
    print("\n--- Upgraded Phase 4: Power Analysis ---")
    
    # Z-scores for alpha and statistical power
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    
    p1 = baseline_rate
    p2 = baseline_rate - mde
    
    # Pooled variance
    pooled_variance = p1 * (1 - p1) + p2 * (1 - p2)
    
    # Standard sample size formula for two proportions
    n = ((z_alpha + z_power) ** 2 * pooled_variance) / (mde ** 2)
    required_n = int(np.ceil(n))
    
    print(f"Baseline Churn: {baseline_rate*100:.1f}% | Expected Reduction (MDE): {mde*100:.1f}%")
    print(f"To achieve {power*100}% statistical power, you need {required_n} users PER GROUP (Total: {required_n * 2}).")
    
    return required_n * 2

def run_monte_carlo_simulation(target_segment_df, n_iterations=1000):
    """
    Runs the A/B test thousands of times to find the true expected outcome,
    rather than relying on a single lucky/unlucky randomized split.
    """
    print(f"\n--- Running Monte Carlo A/B Test Simulator ({n_iterations} iterations) ---")
    
    # Convert dataframe to list of dicts for ultra-fast looping
    users = target_segment_df.to_dict('records')
    n_users = len(users)
    
    results_diff = []
    p_values = []
    
    for _ in range(n_iterations):
        # Shuffle indices for a random 50/50 split
        shuffled_idx = np.random.permutation(n_users)
        split_idx = n_users // 2
        
        control_idx = shuffled_idx[:split_idx]
        treatment_idx = shuffled_idx[split_idx:]
        
        # Simulate coin flips for Churn based on each user's specific probability
        control_churn = [np.random.binomial(1, users[idx]['prob_control']) for idx in control_idx]
        treatment_churn = [np.random.binomial(1, users[idx]['prob_treatment']) for idx in treatment_idx]
        
        c_rate = np.mean(control_churn)
        t_rate = np.mean(treatment_churn)
        
        # Calculate absolute difference
        diff = c_rate - t_rate
        results_diff.append(diff)
        
        # Fast Z-test for this specific iteration
        p_pool = (sum(control_churn) + sum(treatment_churn)) / n_users
        if p_pool == 0 or p_pool == 1:
            p_values.append(1.0) # Fail-safe for extreme uniform outcomes
            continue
            
        se = np.sqrt(p_pool * (1 - p_pool) * (1/len(control_idx) + 1/len(treatment_idx)))
        z_stat = diff / se if se != 0 else 0
        p_val = stats.norm.sf(z_stat) # 1-sided p-value
        p_values.append(p_val)
        
    # Aggregate Monte Carlo Results
    avg_diff = np.mean(results_diff)
    
    # 95% Confidence Interval via Bootstrapping
    ci_lower, ci_upper = np.percentile(results_diff, [2.5, 97.5]) 
    
    # How often did our experiment actually reach statistical significance?
    power_achieved = np.mean([1 if p < 0.05 else 0 for p in p_values]) * 100
    
    print(f"Average Absolute Churn Reduction: {avg_diff * 100:.2f}%")
    print(f"95% Confidence Interval: [{ci_lower * 100:.2f}%, {ci_upper * 100:.2f}%]")
    print(f"Simulation Win Rate (p < 0.05): {power_achieved:.1f}%")
    
    return avg_diff, ci_lower, ci_upper, power_achieved

if __name__ == "__main__":
    from src.preprocessing import load_and_clean_data
    from src.uplift import build_t_learner, categorize_segments
    
    # Standalone Test
    df = load_and_clean_data()
    uplift = categorize_segments(build_t_learner(df))
    
    # Isolate the targeted users
    persuadables = uplift[uplift['segment'] == 'Persuadable']
    
    # 1. Check if we have enough sample size
    baseline = persuadables['prob_control'].mean()
    mde = baseline - persuadables['prob_treatment'].mean()
    calculate_required_sample_size(baseline, mde)
    
    # 2. Run the 1,000 iteration simulation
    run_monte_carlo_simulation(persuadables)