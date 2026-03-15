import os , math , warnings
import numpy as np 
import pandas as pd
from dataclasses import dataclass
from typing import List, Tuple

from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_error
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import PowerTransformer
from sklearn.isotonic import IsotonicRegression


import lightgbm as lgb
from xgboost import XGBRegressor
from catboost import CatBoostRegressor , Pool

warnings.filterwarnings("ignore")
np.set_printoptions(suppress= True)

SEED = 42
N_FOLDS  = 5
CV_SEEDS = [42] 
DATA_DIR = "../input/train.csv"
ID_COL = "id"
TARGET_COL = "BeatsPerMinute"

BASE_NUM_COLS =['RhythmScore','AudioLoudness','VocalContent','AcousticQuality',
    'InstrumentalScore','LivePerformanceLikelihood','MoodScore',
    'TrackDurationMs','Energy'
]

@dataclass
class CVResult:
    oof : np.ndarray
    test_pred: np.ndarray
    fold_metrics : List[float]
    best_iters : List[int]
    


#the quantiles will be passed like q =[0.25,0.5,0.75]
def compute_bin_edges(train_col : pd.Series , q:List[float]) -> np.ndarray:
    #qunatiles outside the range of 0 and 1 will be clipped to 0 and 1 ex -0.2 ->0 and 1.2->1
    #if any quantiles are repeating the unique function removes the duplicates
    qs = np.unique(np.clip(q , 0.0 , 1.0))
    
    #now get the value for the quantiles
    edges = np.quantile( train_col.values , qs)
    edges = np.unique(edges)

    #two quantiles can have same edge if the data has many repeating values 
    #if we have repeating edges all the value will go to the first bin with the first edge the second edge's bin will remain empty
    
    #if due to floting point error two edges do still have same value increase the later one by a samll amount
    for i in range ( 1 ,len(edges)):
        if edges[i] <= edges[i-1]:
            edges[i] = edges[i-1] +1e-9
    
    #add -00 and 00 two both sides so all values will definitely fall into one ofthe bins
    return np.concatenate(( [-np.inf] , edges , [np.inf]))


def apply_bins(col: pd.Series , edges: np.ndarray )-> np.ndarray:
    
    #it calculates what interval all the values of the column fall in given the edges
    # the digitize function returns one based indexed data so we subtract one to get 0 based indexed data
    
    return np.digitize(col.values ,edges) -1


def build_features(train:pd.DataFrame , test :pd.DataFrame , base_cols : List[str]) -> Tuple[pd.DataFrame , pd.DataFrame , List[str]]:
    """Create engineered features on train & test using train-only stats.
    - Pairwise products (including squares) and safe ratios (both directions)
    - Quantile-based bins (quartile & decile) computed from train only
    """
    
    tr = train.copy()
    te = test.copy()
    
    for c in base_cols:
        tr[c] = tr[c].astype(np.float32)
        te[c] = te[c].astype(np.float32)
        
    
    #product and squares
    for i , c1 in enumerate(base_cols):
        v1_tr = tr[c1]
        v1_te = tr[c1]
        tr[f"{c1}_sq"] = v1_tr * v1_tr
        te[f"{c1}_sq"] = v1_te * v1_te
        for j in range ( i+1 , len(base_cols)):
            c2 = base_cols[j]
            tr[f"{c1}_x_{c2}"] = v1_tr * tr[c2]
            te[f"{c1}_x_{c2}"] = v1_te * te[c2]
    
    #safe ratios (both directions)
    #adding a epsilon value so that there is no division by zero
    eps =  1e-6
    for c1,c2 in zip(base_cols, base_cols[1:]):
        tr[f"{c1}_div_{c2}"] = tr[c1] / (tr[c2].abs() + eps)
        te[f"{c1}_div_{c2}"] = te[c2] / (te[c2].abs() + eps)
        
    
    # quantile bins
    quart_q = [0.25, 0.5 , 0.75]
    dec_q = [i/10 for i in range (1,10)]
    for c in base_cols :
        edges4 = compute_bin_edges(tr[c] , quart_q)
        edges10 =compute_bin_edges(tr[c] , dec_q)

        tr[f"{c}_quartile"] = apply_bins( tr[c] ,edges4).astype(np.int8)
        te[f"{c}_quartile"] = apply_bins(te[c] , edges4).astype(np.int8)
        tr[f"{c}_decile"] = apply_bins(tr[c] ,edges10).astype(np.int8)
        te[f"{c}_decile"] = apply_bins(te[c] , edges10).astype(np.int8)

    
    
    feat_cols = [ c for c in tr.columns  if c not in [ID_COL , TARGET_COL]]
    
    return tr , te , feat_cols


if __name__ == "__main__":
    train_df = pd.read_csv("../input/train.csv")
    test_df = pd.read_csv("../input/test.csv")
    
    train_fe , test_fe , featured_cols= build_features(train_df , test_df, BASE_NUM_COLS)
    
    
    
    train_fe.to_parquet("../input/train_featured.parquet" , index = False)
    test_fe.to_parquet("../input/test_featured.parquet" , index = False)
    
    train_fe.columns
    