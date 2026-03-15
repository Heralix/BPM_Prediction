import warnings
import model_dispatcher

# RAPIDS Imports
import cudf
import cupy as cp  # Use cupy for GPU array operations
import xgboost as xgb
from sklearn.model_selection import KFold
from cuml.metrics import mean_squared_error


# Scikit-Optimize for hyperparameter tuning
from skopt import gp_minimize

# --- Global Settings ---
SEED = 42
N_FOLDS = 5
DATA_DIR = "../input/train_featured.parquet"
ID_COL = "id"
TARGET_COL = "BeatsPerMinute"

# Suppress potential UserWarning from skopt about duplicate points
warnings.filterwarnings("ignore", category=UserWarning)

def rmse(y_true, y_pred):
    """
    Calculates Root Mean Squared Error on CuPy arrays.
    """
    return cp.sqrt(mean_squared_error(y_true, y_pred))
def objective(params, X: cudf.DataFrame, y: cudf.Series, xgboost_config: dict):
    """
    Objective function for skopt to minimize.
    It performs cross-validation on the GPU using XGBoost.
    """
    # Map skopt's nameless parameter list to a named dictionary
    param_dict = dict(zip(xgboost_config["param_names"], params))
    # Add fixed parameters (like device, tree_method, etc.)
    param_dict.update(xgboost_config["fixed_params"])

    # Ensure integer types for parameters that require it
    for p in ["n_estimators", "max_depth"]:
        if p in param_dict:
            param_dict[p] = int(param_dict[p])    

    # Use cuML's KFold for GPU-native data splitting
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    
    fold_scores = []
    
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y), 1):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        # Initialize and train the XGBoost model
        model = xgboost_config["model_class"](**param_dict)
        model.fit(
            X_tr, y_tr,
            verbose=False  # eval_set removed
        )
        
        # Make predictions (returns a cupy array)
        va_pred = model.predict(X_va)
        
        # Calculate metric on the GPU
        fold_rmse = rmse(y_va, va_pred)
        fold_scores.append(fold_rmse.item())  # move scalar from GPU to CPU

    # The score to be minimized is the average RMSE across all folds
    score = cp.mean(cp.array(fold_scores))
    print(f"[XGBoost] CV RMSE: {score:.5f}")
    return score.item()


if __name__ == "__main__":
    # Load the XGBoost configuration from the dispatcher
    xgboost_config = model_dispatcher.models["xgboost"]
    
    # Load data directly into a cuDF DataFrame for GPU processing
    df = cudf.read_parquet(DATA_DIR)
    
    y = df[TARGET_COL]
    X = df[model_dispatcher.models["features"]]

    # Run the Bayesian optimization using gp_minimize
    res = gp_minimize(
        func=lambda p: objective(p, X, y, xgboost_config),
        dimensions=xgboost_config["param_space"],
        n_calls=35,           # Total number of different hyperparameter sets to test
        n_random_starts=5,    # Number of initial random trials before intelligent search
        random_state=SEED,
        verbose=True          # Print progress
    )

    print(f"Best CV RMSE: {res.fun:.5f}")
    
    # Combine the best dynamic params with the fixed ones for a full config
    best_params = dict(zip(xgboost_config["param_names"], res.x))
    print("Best Dynamic Params:", best_params)
