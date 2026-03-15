import cudf
import cupy
import numpy as cpu_np # Import standard NumPy for the final calculation
from cuml.metrics import mean_squared_error
from cuml.neighbors import NearestNeighbors
from skopt import gp_minimize, space
from functools import partial

def optimize(params, input_dir):
    df = cudf.read_csv(input_dir)
    features = [f for f in df.columns if f not in ("id", "BeatsPerMinute", "bins", "fold")]
    stretch_factor = params[0]
    
    rmse_list = []
    for fold in range(10):
        train_df = df[df['fold'] != fold].reset_index(drop=True)
        val_df = df[df['fold'] == fold].reset_index(drop=True)

        X_train = train_df[features]
        y_train = train_df["BeatsPerMinute"].values
        X_val = val_df[features]
        y_val = val_df["BeatsPerMinute"].values

        model = NearestNeighbors(n_neighbors=1)
        model.fit(X_train)

        distances, pred_index = model.kneighbors(X_val)
        
        # Fix for AttributeError
        distances = distances.values.ravel()
        pred_index = pred_index.values.ravel()
        
        y_preds = y_train[pred_index].copy()
        
        mean_train_y = cupy.nanmean(y_train)
        y_preds[distances >= 1] = mean_train_y
        
        y_pred_stretched = mean_train_y + (y_preds - mean_train_y) * cupy.exp(stretch_factor)
        
        rmse = cupy.sqrt(mean_squared_error(y_val, y_pred_stretched))
        # .item() moves single float from GPU to CPU
        rmse_list.append(rmse.item()) 
    
    # Fix for TypeError: Use standard NumPy for a CPU list
    return cpu_np.mean(rmse_list)

def strect_knn(stretch_factor):
    sub_df = cudf.read_csv("../output/knn2.0.csv")
    train_df = cudf.read_csv("../input/train.csv")
    mean = train_df["BeatsPerMinute"].mean()
    results = sub_df["BeatsPerMinute"].values
    stretched_results = mean +(results - mean)*cupy.exp(stretch_factor)
    
    sub_df["BeatsPerMinute"] = stretched_results
    sub_df.to_csv("../output/knn_stretched1.0.csv" , index= False)   

if __name__ == "__main__":
    strect_knn( stretch_factor = -6.6567)
    # param_space = [
    #     space.Real(-10.0, -4.0, prior='uniform', name="stretch_factor")
    # ]
    
    # optimization_function = partial(
    #     optimize,
    #     input_dir="../input/train_kfold.csv"
    # )
    
    # # skopt (the optimizer) still runs on the CPU, but it calls
    # # the 'optimize' function which performs all heavy work on the GPU.
    # result = gp_minimize(
    #     optimization_function,
    #     dimensions=param_space,
    #     n_calls=20,
    #     n_random_starts=5,
    #     verbose=True,
    #     random_state=42
    # )
    
    # best_stretch_factor = result.x[0]
    # best_rmse = result.fun

    # print(f"\nBest stretch factor: {best_stretch_factor:.4f}")
    # print(f"Best validation RMSE: {best_rmse:.4f}")

#Best stretch factor: -6.6567