import pandas as pd 
import numpy as np

from sklearn.metrics import root_mean_squared_error

from skopt import gp_minimize
from skopt import space
from skopt.plots import plot_convergence

from functools import partial

import model_dispatcher 
import optimal_hyperparameters

import argparse

import joblib

def optimize(params ,df , model ,features ):
    stretch_factor = params[0]
    rmse_list = []
    for fold in range (5):
        val_df = df[df['fold'] == fold ]
                
        y_preds = model.predict(val_df[features])
        y_true = val_df["BeatsPerMinute"]
        
        mean = df["BeatsPerMinute"].mean()
        y_pred_stretched = mean + (y_preds - mean ) * np.exp(stretch_factor)
        rmse = root_mean_squared_error( y_true , y_pred_stretched)
        rmse_list.append(rmse)
    
    return np.mean(rmse_list)


def stretch_inputs(stretch_factor , results_df ,class_name ):
    train_df = pd.read_csv("../input/train.csv")
    mean = train_df["BeatsPerMinute"].mean()
    
    old_preds =results_df["BeatsPerMinute"] 

    new_preds = mean + (old_preds - mean) * np.exp(stretch_factor)
    
    df["BeatsPerMinute"] = new_preds 
    df.to_csv(f"../output/{class_name}_stretched_1.0.csv" , index = False)
    print(f" saved file to ../output/{class_name}_stretched_1.0.csv")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_class",
        type = str,
    )
    parser.add_argument(
        "--to_train",
        action = "store_true",
    )
    
    args = parser.parse_args()
    
    
    model_class_name = args.model_class
    fitted_model = joblib.load(f"../models/{model_class_name}_tuned_1.0.joblib")
    
    if not args.to_train:
        df = pd.read_csv("../output/catboost_tuned_1.0.csv")
        stretch_inputs(stretch_factor= 0.5707 , results_df=df ,class_name= model_class_name)
    
    else:
        
        model_bundle = model_dispatcher.models[model_class_name]
        model_class  = model_bundle["model_class"]
        features = model_bundle["features"]
        params = optimal_hyperparameters.model_parameters[model_class_name]
        
        model = fitted_model
        
        df = pd.read_csv('../input/train_kfold.csv')
        param_space = [space.Real(-0.5 , 1.0 , prior= 'uniform' , name ="stretch_factor")]
        
        optimization_function = partial (
            optimize,
            df=df,
            model = model,
            features = features
        )
        result = gp_minimize(
            optimization_function,
            dimensions=param_space,
            n_calls=40,
            n_random_starts=10,
            verbose=True,
        )
        best_stretch_factor = result.x[0]
        best_rmse = result.fun

        print(f"\nBest stretch factor: {best_stretch_factor:.4f}")
        print(f"Best validation RMSE: {best_rmse:.4f}")

#for light gbm original space was(-5.0,5.0)
#and then (-2.0 , 1.0)
#optimal value found to be 0.0348
#xgboost stretch factor 0.0595
#random forest  stretch factor 0.7664
#catboost stretch factor 0.5707