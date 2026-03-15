import pandas as pd 
import os 
def submit (value , value_name):
    df = pd.read_csv("../input/sample_submission.csv")
    df["BeatsPerMinute"] = value
    path = os.path.join("../output" ,f"{value_name}1.0.csv")
    df.to_csv(path , index=False)

if __name__=="__main__":
    df = pd.read_csv("../input/train.csv")
    mean = df["BeatsPerMinute"].mean()
    median = df["BeatsPerMinute"].median()
    
    print(mean,median)
    submit(value= mean , value_name="mean")
    submit(value= median , value_name="median")
    