import pandas as pd
import numpy as np
from skopt import gp_minimize
from skopt.space import Real
from functools import partial
from sklearn.metrics import mean_squared_error
import os

# --- Core Functions ---

def rmse(y_true, y_pred):
    """Computes the Root Mean Squared Error."""
    return np.sqrt(mean_squared_error(y_true, y_pred))

def _stretch_objective(params, y_true, y_preds, clip_lo, clip_hi, rmse_func):
    """
    Internal objective function for skopt to minimize. It applies the stretch
    formula and calculates the RMSE.
    """
    stretch_factor = params[0]
    target_mean = y_true.mean()
    print("Started")
    
    # Apply the stretch formula
    y_pred_stretched = target_mean + (y_preds - target_mean) * np.exp(stretch_factor)
    
    # Clip the predictions to the defined bounds
    y_pred_stretched = np.clip(y_pred_stretched, clip_lo, clip_hi)
    
    return rmse_func(y_true, y_pred_stretched)

def find_optimal_stretch_factor(y_true, y_preds, clip_lo, clip_hi, rmse_func):
    """
    Finds the optimal stretch factor using Bayesian optimization (gp_minimize).
    """
    # Create a partial function with our data fixed, so skopt can call it with just the params
    objective_fn = partial(_stretch_objective, 
                           y_true=y_true, 
                           y_preds=y_preds, 
                           clip_lo=clip_lo, 
                           clip_hi=clip_hi, 
                           rmse_func=rmse_func)
    
    # Define the search space for the stretch factor
    space = [Real(-0.1, 0.1, name='stretch_factor')]
    
    # Run the optimization
    opt_result = gp_minimize(
        func=objective_fn,
        dimensions=space,
        n_calls=20,
        random_state=42,
        n_initial_points=10
    )
    
    best_stretch_factor = opt_result.x[0]
    best_stretch_rmse = opt_result.fun
    
    return best_stretch_factor, best_stretch_rmse

# --- Main Execution ---

def run_optimization():
    """
    Loads data, runs the stretch factor optimization, and prints the results.
    """
    # --- Configuration ---
    # Adjust these paths and column names if they are different
    TRAIN_FILE = '../input/train.csv'
    PREDS_FILE = '../output/train_predictions.csv'
    TARGET_COL = 'BeatsPerMinute'       # The name of your target column in train.csv
    PRED_COL = 'prediction'  # The name of the prediction column in train_predictions.csv
    ID_COL = 'id'            # A common ID column to merge the files on

    # --- Load Data ---
    try:
        print(f"Loading true values from '{TRAIN_FILE}'...")
        train_df = pd.read_csv(TRAIN_FILE)
        print(f"Loading predictions from '{PREDS_FILE}'...")
        preds_df = pd.read_csv(PREDS_FILE)
    except FileNotFoundError as e:
        print(f"Error: {e}.")
        print("Please ensure both CSV files are in the same directory as this script.")
        return

    # --- Prepare Data ---
    # Merge to ensure proper alignment of predictions and true values
    if ID_COL not in train_df.columns or ID_COL not in preds_df.columns:
        print(f"Error: ID column '{ID_COL}' not found in one or both files. Cannot merge.")
        return
        
    merged_df = pd.merge(train_df[[ID_COL, TARGET_COL]], preds_df[[ID_COL, PRED_COL]], on=ID_COL)
    
    y_true = merged_df[TARGET_COL].values
    y_preds = merged_df[PRED_COL].values

    print(f"\nData loaded. Found {len(merged_df)} matching records.")
    
    # --- Calculate Clipping Bounds & Initial RMSE ---
    # Adaptive clipping bounds from train target
    lo = float(np.quantile(y_true, 0.005))
    hi = float(np.quantile(y_true, 0.995))
    clip_lo = max(lo, 40.0) 
    clip_hi = min(hi, 240.0)
    
    initial_rmse = rmse(y_true, y_preds)
    print(f"Initial RMSE before stretching: {initial_rmse:.5f}")

    # --- Run Optimization ---
    print("\nStarting optimization to find the best stretch factor...")
    best_factor, best_rmse = find_optimal_stretch_factor(
        y_true=y_true,
        y_preds=y_preds,
        clip_lo=clip_lo,
        clip_hi=clip_hi,
        rmse_func=rmse
    )

    # --- Print Results ---
    print("\n--- Optimization Complete ---")
    print(f"Optimal Stretch Factor: {best_factor:.6f}")
    print(f"RMSE after stretching:  {best_rmse:.5f}")
    print("-----------------------------")


if __name__ == "__main__":
    run_optimization()
