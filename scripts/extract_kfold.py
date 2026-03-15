import pandas as pd 
from sklearn.model_selection import StratifiedKFold
# from zipfile import ZipFile
# import os
# os.getcwd()
# with ZipFile("../input/playground-series-s5e9.zip","r") as zipref:
#     zipref.extractall("../input")
#os.remove("../input/playground-series-s5e9.zip")    

#first bin the data then use stratified kfold on the bins to get good distributed kfolds data 

NUM_FOLD = 10

df = pd.read_csv("../input/train.csv")
df

import seaborn as sns

sns.boxplot(data = df , x = "BeatsPerMinute")

df["bins"] = pd.cut(x=df["BeatsPerMinute"] , bins=10,labels=False)
df

df = df.sample(frac=1).reset_index(drop=True)
df["fold"]=-1
kf = StratifiedKFold(n_splits=NUM_FOLD)

for fold ,(train_idx,val_idx) in enumerate(kf.split(df,df["bins"])):
    df.loc[val_idx , "fold"] = fold
    
df.to_csv("../input/train_kfold.csv" , index =None)