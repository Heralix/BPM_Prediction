import pandas as pd 
from sklearn.metrics import root_mean_squared_error
import os 
import argparse
import lightgbm 
import joblib 
def run(fold):
    df = pd.read_csv("../input/train_kfold.csv")  

    df_train  = df[df["fold"]!=fold].reset_index(drop = True)
    df_val =df[df["fold"]==fold].reset_index(drop = True)
    
    X_train = df_train.drop(["id","BeatsPerMinute","fold","bins"] ,axis=1)
    y_train = df_train["BeatsPerMinute"]
    X_val = df_val.drop(["id","BeatsPerMinute","fold","bins"] ,axis=1)
    y_val = df_val["BeatsPerMinute"]
    model = lightgbm.LGBMRegressor(verbose = 0)
    model.fit(X_train , y_train)
    preds = model.predict(X_val)
    print(f" error on fold {fold} is {root_mean_squared_error(y_val, preds)}")
    
    joblib.dump(model , '../models/lgb1.0.joblib')    
    
    
    model = lightgbm.LGBMRegressor(verbose = 0)
    model.fit (df.drop(["id","BeatsPerMinute","fold","bins"],axis=1) , df["BeatsPerMinute"] )

    preds = model.predict(df.drop(["id","BeatsPerMinute","fold","bins"],axis=1))
    print(f"error for whole data is {root_mean_squared_error(df["BeatsPerMinute"], preds) }  ")
    
    test_df = pd.read_csv("../input/test.csv")
    X = test_df.drop(["id"] ,axis =1)
    
    y_pred = model.predict(X)
    
    # sample_df = pd.read_csv("../input/sample_submission.csv")
    # sample_df["BeatsPerMinute"] = y_pred
    # sample_df.to_csv("../output/light_gbm_1.0.csv", index= False)    
    # print("Saved output successfully")
    
if __name__ =="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fold",
        type = int,
    )
    args = parser.parse_args()
    run(fold=args.fold)
    
    
    
