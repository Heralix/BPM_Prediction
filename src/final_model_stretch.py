import pandas as pd
import numpy as np
import os

def apply_stretch_to_submission():
    """
    Loads a submission file, applies a predefined stretch factor to the
    predictions, and saves a new stretched submission file.
    """
    # --- Configuration ---
    # Adjust these as needed
    SUBMISSION_FILE = '../output/submission.csv'
    TRAIN_FILE = '../input/train.csv'
    OUTPUT_FILE = '../output/stretched_submission3.csv'
    
    TARGET_COL = 'BeatsPerMinute'       # The name of your target column
    ID_COL = 'id'            # The name of your ID column

    # --- SET YOUR STRETCH FACTOR HERE ---
    STRETCH_FACTOR = 0.003 # Example value, replace with your optimal factor

    # --- Load Data ---
    try:
        print(f"Loading submission file from '{SUBMISSION_FILE}'...")
        submission_df = pd.read_csv(SUBMISSION_FILE)
        print(f"Loading training data from '{TRAIN_FILE}' to calculate target mean...")
        train_df = pd.read_csv(TRAIN_FILE)
    except FileNotFoundError as e:
        print(f"Error: {e}.")
        print("Please ensure both CSV files are in the same directory as this script.")
        return

    # --- Calculate Mean and Clipping Bounds from Training Data ---
    if TARGET_COL not in train_df.columns:
        print(f"Error: Target column '{TARGET_COL}' not found in '{TRAIN_FILE}'.")
        return
        
    y_true = train_df[TARGET_COL].values
    target_mean = y_true.mean()

    # Calculate consistent clipping bounds
    lo = float(np.quantile(y_true, 0.005))
    hi = float(np.quantile(y_true, 0.995))
    clip_lo = max(lo, 40.0)
    clip_hi = min(hi, 240.0)
    
    print(f"\nUsing a predefined stretch factor of: {STRETCH_FACTOR}")
    print(f"Calculated target mean from train data: {target_mean:.4f}")

    # --- Apply Stretching Formula ---
    if TARGET_COL not in submission_df.columns:
        print(f"Error: Target column '{TARGET_COL}' not found in '{SUBMISSION_FILE}'.")
        return

    y_preds = submission_df[TARGET_COL].values
    
    # Apply the formula
    y_pred_stretched = target_mean + (y_preds - target_mean) * np.exp(STRETCH_FACTOR)
    
    # Clip the final predictions
    y_pred_stretched_clipped = np.clip(y_pred_stretched, clip_lo, clip_hi)

    print(f"Applied stretching and clipping to {len(submission_df)} predictions.")

    # --- Save New Submission File ---
    stretched_submission_df = pd.DataFrame({
        ID_COL: submission_df[ID_COL],
        TARGET_COL: y_pred_stretched_clipped
    })
    
    stretched_submission_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSuccessfully saved stretched predictions to '{OUTPUT_FILE}'.")


if __name__ == "__main__":
    apply_stretch_to_submission()
