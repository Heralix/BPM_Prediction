import pandas as pd 
import numpy as np 

from functools import partial

from skopt import gp_minimize
from skopt import space

from sklearn.metrics import root_mean_squared_error 

import lightgbm 

def optimize(params ,input_dir):
    df = pd.read_csv(input_dir)
    features = [f for f in df.drop(["id","BeatsPerMinute","bins", "fold"] ,axis =1 ).columns]
    stretch_factor = params[0]
    rmse_list = []
    for fold in range (5):
        train_df = df[df['fold'] !=fold]
        val_df = df[df['fold'] == fold ]
        
        model = lightgbm.LGBMRegressor(verbose = 0)
        model.fit( train_df[features] ,train_df["BeatsPerMinute"])
        
        y_preds = model.predict(val_df[features])
        y_true = val_df["BeatsPerMinute"]
        
        mean = train_df["BeatsPerMinute"].mean()
        y_pred_stretched = mean + (y_preds - mean ) * np.exp(stretch_factor)
        rmse = root_mean_squared_error( y_true , y_pred_stretched)
        rmse_list.append(rmse)
    
    return np.mean(rmse_list)
            
def stretch_pred(stretch_factor):
    train_df = pd.read_csv("../input/train.csv")
    mean = train_df["BeatsPerMinute"].mean()
    lgb_sub_df = pd.read_csv("../output/light_gbm_1.0.csv")
    y_preds = lgb_sub_df["BeatsPerMinute"]
    stretched_preds = mean +(y_preds - mean)* np.exp(stretch_factor)
    lgb_sub_df ["BeatsPerMinute"] = stretched_preds
    
    lgb_sub_df.to_csv("../output/lgb_stretched_1.0.csv", index=False)
    
if __name__ == "__main__":
    
    param_space = [space.Real(-0.6,-0.5 , prior= 'uniform' , name ="stretch_ factor")]
    
    optimization_function = partial (
        optimize,
        input_dir = "../input/train_kfold.csv"
    )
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
    
    stretch_pred(stretch_factor=-0.5716 )


#originally the space was (0.1, 5)
#then tried on (0.01,0.1)
#then tried on (0.001,0.01)
#then tried on (0.,0.001)
#then tried on (-5.,0.0)
#then tried on (-0.6.,-0.5)
#Best stretch factor: -0.5716

