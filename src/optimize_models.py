import pandas as pd 
import numpy as np 

import cudf 
import cupy as cp


from functools import partial

from skopt import gp_minimize
from skopt.plots import plot_convergence

from sklearn.metrics import root_mean_squared_error 
from sklearn.model_selection import KFold

import argparse

import model_dispatcher

import matplotlib.pyplot as plt

import warnings

def optimize(params, param_names , model_class ,df, features,fixed_params ):
    params = dict (zip(param_names , params))
    kwargs = params.copy()
    kwargs = kwargs | fixed_params
    
    model =  model_class( ** kwargs)
    
    kf = KFold(n_splits = 5)
    
    rmse = []
    
    for train_dx, val_idx in kf.split(df):
        train_df = df.iloc[train_dx ]
        val_df = df.iloc[val_idx]
        
        X_train = train_df[features]
        X_val = val_df[features]
        
        y_train = train_df["BeatsPerMinute"]
        y_val = val_df["BeatsPerMinute"]

        model.fit(X_train , y_train)
        preds = model.predict(X_val)
        if 'cudf' in str(type(y_val)):
            y_true_np = y_val.to_numpy() # Use .to_numpy() or .get()
        else: # It's a pandas Series
            y_true_np = y_val.values
            
        if 'cupy' in str(type(preds)):
            preds_np = preds.get() # Convert from cupy array to numpy array
        elif "cudf" in str(type(preds)):
            preds_np = preds.to_numpy()
        else: # It's already a numpy array from sklearn/lgbm
            preds_np = preds
        fold_rmse = root_mean_squared_error(y_true_np , preds_np)
        rmse.append(fold_rmse)
    print(np.mean(rmse))
    return np.mean(rmse)


        
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_class",
        type = str,
    )
    args = parser.parse_args()
    model_bundle = model_dispatcher.models[args.model_class]
    
    
    param_space = model_bundle["param_space"]
    param_names = model_bundle["param_names"]
    model_class = model_bundle["model_class"]
    fixed_params = model_bundle["fixed_params"]
    uses_gpu = model_bundle["uses_gpu"]
    

    
    if uses_gpu :
        df = pd.read_parquet("../input/train_featured.parquet")
        #df = df.sample(n = 5000).reset_index(drop = True) 
    else: 
        df = pd.read_parquet("../input/train_featured.parquet")
        #df = df.sample(n = 5000).reset_index(drop = True) 

    features = df.drop( ["id" , "BeatsPerMinute"] , axis = 1).columns
    optimization_function = partial(
        optimize,
        param_names = param_names,
        model_class = model_class,
        df=df,
        features = features,
        fixed_params = fixed_params,
    )
    
    print("Starting hyperparameter optimization")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore" , category= UserWarning)
        result = gp_minimize(
            optimization_function,
            dimensions = param_space,
            n_calls = 20,
            n_random_starts= 5,

        )
    best_params =dict(
        zip(
            param_names,
            result["x"]
        )
    )
    best_rmse =result.fun
    print("Model class ",args.model_class)
    print(f"best_params are {best_params}")
    print(f"Lowest rmse is {best_rmse}")
    plot_convergence(result)
    plt.show()
    
    
#light_gbm :- best_params 
#best_params are {'n_estimators': np.int64(28), 'learning_rate': 0.21020477004218752, 'num_leaves': np.int64(5), 'max_depth': np.int64(3), 'reg_alpha': 0.12484916736504509, 'reg_lambda': 1.0, 'min_child_samples': np.int64(1), 'subsample': 0.3, 'colsample_bytree': 0.8831448632363208}

#xgboost :- best_params
#best_params are {'n_estimators': np.int64(535), 'learning_rate': 0.01, 'max_depth': np.int64(3), 'subsample': 1.0, 'colsample_bytree': 0.5, 'gamma': 0.0, 'reg_alpha': 1.0, 'reg_lambda': 1.0}

#random_forest
#{'n_estimators': np.int64(1000), 'max_depth': np.int64(6), 'max_features': 1.0, 'min_samples_split': np.int64(2), 'min_samples_leaf': np.int64(20)}

#linear regression
#best_params are {'fit_intercept': True, 'algorithm': 'qr'}

#lasso regression 
#best_params are {'alpha': 0.0001, 'fit_intercept': np.True_}

#ridge regression
#best_params are {'alpha': 87.68696548382854, 'fit_intercept': True}

#Model class  catboost
#best_params are {'iterations': np.int64(512), 'learning_rate': 0.012195533869004736, 'depth': np.int64(4), 'l2_leaf_reg': 2.98714293348647, 'subsample': 0.8630321337986517, 'colsample_bylevel': 0.7160830770582429}

