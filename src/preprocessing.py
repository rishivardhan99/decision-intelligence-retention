# src/preprocessing.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

def load_and_clean_data(url=DATA_URL):
    """Fetches and cleans the Telco Customer Churn dataset."""
    df = pd.read_csv(url)
    
    # Drop customerID as it's not a predictive feature
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
        
    # Clean TotalCharges: handle empty spaces by replacing with NaN
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(r'^\s*$', pd.NA, regex=True))
    
    # Drop rows with NaN TotalCharges (~11 rows)
    df = df.dropna(subset=['TotalCharges'])
    
    return df

def get_preprocessor(df):
    """Builds the column transformer for numerical and categorical features."""
    X = df.drop(columns=['Churn'])
    
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['number', 'float64', 'int64']).columns.tolist()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), categorical_cols)
        ]
    )
    return preprocessor, numerical_cols, categorical_cols

def preprocess_for_training(df, target_col='Churn'):
    """Processes the dataframe into train/test splits, scaled and encoded."""
    # Extract target and features
    y = df[target_col].apply(lambda x: 1 if x == 'Yes' else 0)
    X = df.drop(columns=[target_col])
    
    # Split BEFORE scaling/encoding to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Build preprocessor
    preprocessor, num_cols, cat_cols = get_preprocessor(df)
    
    # Fit and transform training data, transform test data
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Get feature names back for interpretability
    cat_features = preprocessor.named_transformers_['cat'].get_feature_names_out(cat_cols)
    feature_names = num_cols + list(cat_features)
    
    # Convert back to DataFrame
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names, index=X_test.index)
    
    return X_train_df, X_test_df, y_train, y_test, preprocessor, feature_names
