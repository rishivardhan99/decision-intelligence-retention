# 🛡️ Decision Intelligence System for Customer Retention

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![DoWhy](https://img.shields.io/badge/DoWhy-Causal_AI-purple)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A prescriptive analytics engine that shifts from *predicting* churn to *optimizing* retention budgets using Machine Learning, Causal Inference, and Uplift Modeling.

> **Business Impact:** This system doesn't just predict who will leave; it identifies the precise "Persuadable" cohort, proves causality of interventions, and optimizes marketing spend. In simulated environments, the budget optimization engine increased campaign ROI from **177% to 470%** while achieving 100% statistical power in a Monte Carlo A/B test.

---

## 📸 Dashboard Preview

### 1. Predictive Analytics & Causal Rigor
*Identifying persuadable cohorts and proving interventions mathematically.*
![Predictive and Causal Base](Screenshot%202026-04-27%20184121.png)
![Causal Assumptions](Screenshot%202026-04-27%20184130.png)

### 2. Financial ROI & Budget Optimization
*Maximizing net profit under strict marketing budget constraints.*
![Financial Optimization](Screenshot%202026-04-27%20184139.png)

### 3. Monte Carlo A/B Test Simulator
*Stressing the campaign through 1,000 parallel A/B tests to calculate statistical confidence.*
![Monte Carlo Simulation](Screenshot%202026-04-27%20184149.png)

---

## 🚀 Quick Start (Local Installation)

Run the full pipeline and launch the interactive dashboard on your local machine.

```bash
# 1. Clone the repository
git clone https://github.com/rishivardhan99/decision-intelligence-retention.git
cd decision-intelligence-retention

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Decision Engine GUI
streamlit run app/streamlit_app.py
```

---

## 🧠 System Architecture

This project evolves a standard "Customer Churn" model into a true **Decision Intelligence System** via a 7-step pipeline:

1. **Data Ingestion & Preprocessing:** Raw Telco data is cleaned, missing values handled, categorical variables safely encoded, and numerical variables scaled without data leakage.
2. **Predictive Layer:** An `XGBoost` classifier predicts baseline churn risk.
3. **Explainability Layer:** `SHAP` values deconstruct the XGBoost predictions to explain precisely what features influence a specific user's churn.
4. **Causal Layer:** A `DoWhy` causal graph mathematically proves whether a feature (like a Month-to-month contract) directly *causes* churn, rather than just correlating with it (via Backdoor Criterion).
5. **Uplift Layer:** A T-Learner algorithm splits the customer base into four marketing quadrants to identify the **"Persuadables"** (customers who will stay *only* if treated).
6. **Simulation Layer:** A Monte Carlo A/B Test Engine simulates applying interventions exclusively to the Persuadables and calculates the statistically proven churn reduction and 95% Confidence Intervals.
7. **Presentation Layer:** A `Streamlit` Dashboard visualizes the entire system for business stakeholders.

---

## 📂 Directory Structure

```text
decision-intelligence-retention/
│
├── data/                   # Target directory for local datasets 
├── src/                    # Core Business & ML Logic
│   ├── preprocessing.py    # Data cleaning, scaling, and ColumnTransformers
│   ├── model.py            # Logistic Regression baseline & XGBoost pipeline
│   ├── explain.py          # SHAP Global and Local explainability
│   ├── causal.py           # DoWhy Causal DAGs and Sensitivity Refuters
│   ├── uplift.py           # T-Learner implementation & User Segmentation
│   ├── roi.py              # Financial LTV and Campaign Cost calculators
│   ├── optimization.py     # Budget constraint greedy optimization algorithm
│   └── ab_test.py          # Power analysis & Monte Carlo simulation engine
│
├── app/                    # Presentation Layer
│   └── streamlit_app.py    # Interactive GUI with cached ML state
│
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## 🛠️ Tech Stack & Libraries

* **`pandas` & `numpy`**: Backbone for data manipulation, vector math, and probabilistic drawing.
* **`scikit-learn`**: Feature preprocessing (`StandardScaler`, `OneHotEncoder`) and baseline modeling.
* **`xgboost`**: Advanced gradient-boosted decision trees (`XGBClassifier`) used as the primary predictive engine.
* **`shap`**: Game-theoretic approach to explain the output of the machine learning model locally and globally.
* **`dowhy`**: Microsoft's framework for causal inference to answer "What if?" causal questions using Pearl's backdoor criterion.
* **`scipy.stats`**: The statistical mathematics behind the simulated A/B test (Z-scores, p-values).
* **`streamlit`**: The front-end framework turning the Python backend into an interactive web app.

---

## 📖 Glossary & Methodologies

#### Machine Learning Concepts
* **Data Leakage:** Informing the model of test-set statistics before the split. Averted here by fitting the `StandardScaler` only on `X_train`.
* **ROC-AUC:** The ultimate metric used to define how well our model separates churning users from loyal users.

#### Causal Inference & Explainability
* **Confounders (Common Causes):** Third variables that affect both the Treatment and Outcome. Blocked via the Backdoor Criterion.
* **Placebo Refuter:** A stress-test that randomly shuffles treatments to ensure the causal estimate mathematically drops to zero.
* **Local Explainability:** Looking at the exact SHAP base value of one specific user to graph which levers pushed their specific churn risk up or down.

#### Uplift Modeling (T-Learner Quadrants)
* **Persuadables:** Will churn if ignored, but will stay if treated. *The only segment worth targeting.*
* **Sure Things:** Loyal customers. Sending them a discount is a waste of money.
* **Lost Causes:** Furious customers. Sending them a discount is a waste of money; they leave anyway.
* **Sleeping Dogs:** Customers who get annoyed and leave *only* because you contacted them.

---

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/rishivardhan99/decision-intelligence-retention/issues).

## 📝 License
This project is [MIT](https://choosealicense.com/licenses/mit/) licensed.