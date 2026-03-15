import pandas as pd 
import numpy as np
from sklearn.metrics import root_mean_squared_error as rmse
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import joblib
def predict_knn ():
    df = pd.read_csv("../input/train.csv")
    test_df = pd.read_csv("../input/test.csv")
    features = df.drop(["id","BeatsPerMinute"] ,axis =1 ).columns 
    
    for col  in features:
        df[col] = df[col].astype("float32")

    X_train= df[features]
    y_train = df["BeatsPerMinute"]
    X_test = test_df[features]

    # scaler = StandardScaler()
    # X_train_scaled = scaler.fit_transform(X_train)
    # X_test_scaled = scaler.transform(X_test) 

    model = NearestNeighbors(n_neighbors=1 , n_jobs=-1)
    model.fit(X_train)
    
    distances ,pred_index = model.kneighbors(X_test)
    distances = distances.ravel()
    pred_index = pred_index.ravel()
    pred = y_train[pred_index].copy()
    pred[distances>=1] = np.nanmean(y_train)
    print("First 10 predictions:", pred[:10] )
    
    sub_df = pd.read_csv("../input/sample_submission.csv")
    sub_df["BeatsPerMinute"] = pred.values
    
    joblib.dump(model , "../models/knn2.0.joblib")
    sub_df.to_csv("../output/knn2.0.csv", index =False)
  
    

if __name__  == "__main__": 
    predict_knn()
    
    # df = pd.read_csv("../input/train.csv")
    # features = df.drop(["BeatsPerMinute"] ,axis =1 ).columns 
    
    # for col  in features:
    #     df[col] = df[col].astype("float32")
    
    # df_len = len(df)
    # train_size =int( 0.8 * df_len)
    # train_df = df[:train_size]
    # val_df = df [train_size:]
    
    # X_train = train_df.drop(["BeatsPerMinute"] , axis =1).values
    # X_val =  val_df.drop(["BeatsPerMinute"] , axis =1 ).values
    # y_train  = train_df["BeatsPerMinute"].values
    # y_val = val_df ["BeatsPerMinute"].values
    # nn_model = NearestNeighbors(n_neighbors=1, n_jobs=-1)
    # nn_model.fit(X_train)
    
    # distances, pred_index = nn_model.kneighbors(X_val)
    # distances = distances.ravel()
    # pred_index = pred_index.ravel()
    
    # pred = y_train[pred_index].copy()
    # pred[distances>=1] = np.nanmean(y_train)
    # print("First 10 predictions:", pred[:10] )
    # error = rmse(y_val , pred)
    # print(f"error is {error}")
    