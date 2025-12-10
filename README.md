# Universal-Regression-Pipeline-II

### This is a "Mini-AutoML" (Automated Machine Learning) engine.
- This class is not tied to sales or marketing data specifically. It is a general-purpose wrapper that can take any cleaned dataset, test 6 different algorithms, and pick the winner for any continuous target variable (house prices, temperature, stock values, etc.).

### Why is it Generic?
- The "Contestants" are Standard: The self.models dictionary contains the standard toolkit for regression. Whether you are predicting sales or temperature, Random Forest and Linear Regression are valid candidates.
- The Logic is Universal:
  - Cross-Validation (cv=5): It doesn't trust a single run; it verifies consistency.
  - Metric (r2): R-squared is a standard way to measure regression success (1.0 is perfect, 0.0 is randomness) regardless of the data units.
  - Workflow: Train $\rightarrow$ Evaluate $\rightarrow$ Pick Winner $\rightarrow$ Retrain. This is the "Golden Path" for almost all supervised learning.
<img width="2048" height="2048" alt="image" src="https://github.com/user-attachments/assets/91cc7840-660a-4c62-9a17-0fa3d4f0a9ed" />


### Add a drop_cols argument so you can specify what to drop (or drop nothing) depending on the dataset.


```python
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, BayesianRidge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor

# --- THE UNIVERSAL PIPELINE CLASS ---
class ModelPipeline:
    def __init__(self, target_column, drop_cols=None):
        """
        Args:
            target_column (str): The name of the column you want to predict (y).
            drop_cols (list, optional): List of columns to drop from features (X). 
                                        e.g. ['Day', 'ID', 'Date']. Defaults to None.
        """
        self.target_column = target_column
        self.drop_cols = drop_cols if drop_cols else []
        self.best_model = None
        
        # Define the dictionary of models
        self.models = {
            "linear_regression": LinearRegression(),
            "ridge": Ridge(), 
            "lasso": Lasso(),
            "random_forest": RandomForestRegressor(random_state=42),
            "gradient_boosting": GradientBoostingRegressor(random_state=42),
            "bayesian_ridge": BayesianRidge(),
            
            # Robust XGBoost Configuration
            "xgboost": XGBRegressor(
                objective='reg:squarederror',  # Explicit regression objective
                n_estimators=500,              # High number of trees
                learning_rate=0.05,            # Slower learning for better generalization
                max_depth=4,                   # Limit depth to prevent overfitting noise
                subsample=0.8,                 # Use 80% of rows per tree (Stochastic)
                colsample_bytree=0.8,          # Use 80% of features per tree
                n_jobs=-1,                     # Use all CPU cores
                random_state=42
            )
        }

    def train_best_model(self, df):
        """
        Iterates through all models, performs 5-fold CV, picks the winner, 
        and retrains the winner on the full dataset.
        """
        # Prepare X and y
        # We combine the target + any custom columns to drop
        cols_to_drop = [self.target_column] + [c for c in self.drop_cols if c in df.columns]
        
        X = df.drop(columns=cols_to_drop)
        y = df[self.target_column]
        
        best_score = -np.inf
        
        print(f"--- Training Models for Target: '{self.target_column}' ---")
        
        for name, model in self.models.items():
            # cv=5 means 5-Fold Cross Validation
            scores = cross_val_score(model, X, y, cv=5, scoring='r2')
            mean_score = scores.mean()
            
            # Print individual model performance (optional, but helpful)
            print(f"Model: {name:<20} | R2 Score: {mean_score:.4f}")
            
            if mean_score > best_score:
                best_score = mean_score
                self.best_model = model
        
        print(f"\nWINNER: {self.best_model.__class__.__name__} (Score: {best_score:.4f})")
        print("-" * 50)
        
        # Retrain the winner on the full dataset
        self.best_model.fit(X, y)

    def predict(self, df):
        """
        Uses the trained best model to predict values for the input dataframe.
        """
        cols_to_drop = [self.target_column] + [c for c in self.drop_cols if c in df.columns]
        X = df.drop(columns=cols_to_drop)
        return self.best_model.predict(X)

# --- HELPER FUNCTION FOR PLOTTING ---
def create_plot(df, y_actual, y_predicted, title, y_label):
    fig = go.Figure()
    # Actual Data (Solid Line)
    fig.add_trace(go.Scatter(
        x=df['Day'], 
        y=df[y_actual], 
        mode='lines', 
        name='Actual', 
        line=dict(width=2)
    ))
    # Predicted Baseline (Dashed Line)
    fig.add_trace(go.Scatter(
        x=df['Day'], 
        y=df[y_predicted], 
        mode='lines', 
        name='Predicted (Zero Budget)', 
        line=dict(dash='dash', width=2)
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title=y_label,
        legend_title='Legend',
        template='plotly_white'
    )
    fig.show()

```

### How to use this code with your specific data:

```python

# 1. Initialize Pipeline for Sales
# We drop 'Day' because it is not a feature, but we keep everything else
sales_pipeline = ModelPipeline(target_column='sales', drop_cols=['Day'])

# 2. Train (This will print the R2 scores for all models including XGBoost)
sales_pipeline.train_best_model(data_df_gt5)

# 3. Create Predictions (e.g., for the zero budget scenario)
# Assuming you created 'scaled_sales_zero_gt5' earlier
sales_pred_zero = sales_pipeline.predict(scaled_sales_zero_gt5)

# 4. View Results
print("Winning Model Object:", sales_pipeline.best_model)

```


