import lightgbm as lgb 
from skopt import space 
from cuml.ensemble import RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
import xgboost as xgb 
from cuml.linear_model import LinearRegression
from cuml.linear_model import Lasso
from cuml.linear_model import Ridge
from cuml.svm import SVR
from catboost import CatBoostRegressor
import cupy as cp 

models = {
    "features" :['id', 'RhythmScore', 'AudioLoudness', 'VocalContent', 'AcousticQuality',
       'InstrumentalScore', 'LivePerformanceLikelihood', 'MoodScore',
       'TrackDurationMs', 'Energy', 'RhythmScore_sq',
       'RhythmScore_x_AudioLoudness', 'RhythmScore_x_VocalContent',
       'RhythmScore_x_AcousticQuality', 'RhythmScore_x_InstrumentalScore',
       'RhythmScore_x_LivePerformanceLikelihood', 'RhythmScore_x_MoodScore',
       'RhythmScore_x_TrackDurationMs', 'RhythmScore_x_Energy',
       'AudioLoudness_sq', 'AudioLoudness_x_VocalContent',
       'AudioLoudness_x_AcousticQuality', 'AudioLoudness_x_InstrumentalScore',
       'AudioLoudness_x_LivePerformanceLikelihood',
       'AudioLoudness_x_MoodScore', 'AudioLoudness_x_TrackDurationMs',
       'AudioLoudness_x_Energy', 'VocalContent_sq',
       'VocalContent_x_AcousticQuality', 'VocalContent_x_InstrumentalScore',
       'VocalContent_x_LivePerformanceLikelihood', 'VocalContent_x_MoodScore',
       'VocalContent_x_TrackDurationMs', 'VocalContent_x_Energy',
       'AcousticQuality_sq', 'AcousticQuality_x_InstrumentalScore',
       'AcousticQuality_x_LivePerformanceLikelihood',
       'AcousticQuality_x_MoodScore', 'AcousticQuality_x_TrackDurationMs',
       'AcousticQuality_x_Energy', 'InstrumentalScore_sq',
       'InstrumentalScore_x_LivePerformanceLikelihood',
       'InstrumentalScore_x_MoodScore', 'InstrumentalScore_x_TrackDurationMs',
       'InstrumentalScore_x_Energy', 'LivePerformanceLikelihood_sq',
       'LivePerformanceLikelihood_x_MoodScore',
       'LivePerformanceLikelihood_x_TrackDurationMs',
       'LivePerformanceLikelihood_x_Energy', 'MoodScore_sq',
       'MoodScore_x_TrackDurationMs', 'MoodScore_x_Energy',
       'TrackDurationMs_sq', 'TrackDurationMs_x_Energy', 'Energy_sq',
       'RhythmScore_div_AudioLoudness', 'AudioLoudness_div_VocalContent',
       'VocalContent_div_AcousticQuality',
       'AcousticQuality_div_InstrumentalScore',
       'InstrumentalScore_div_LivePerformanceLikelihood',
       'LivePerformanceLikelihood_div_MoodScore',
       'MoodScore_div_TrackDurationMs', 'TrackDurationMs_div_Energy',
       'RhythmScore_quartile', 'RhythmScore_decile', 'AudioLoudness_quartile',
       'AudioLoudness_decile', 'VocalContent_quartile', 'VocalContent_decile',
       'AcousticQuality_quartile', 'AcousticQuality_decile',
       'InstrumentalScore_quartile', 'InstrumentalScore_decile',
       'LivePerformanceLikelihood_quartile',
       'LivePerformanceLikelihood_decile', 'MoodScore_quartile',
       'MoodScore_decile', 'TrackDurationMs_quartile',
       'TrackDurationMs_decile', 'Energy_quartile', 'Energy_decile'],
    
    
   "lightgbm": {
        "model_class" : lgb.LGBMRegressor,
        "param_names" :[ "n_estimators" , "learning_rate" , "num_leaves","max_depth" , "reg_alpha" , "reg_lambda" , "min_child_samples" , "subsample" , "colsample_bytree"],
        "param_space": [
                        space.Integer( low =1000 , high =2000 , name = "n_estimators"),
                        space.Real(low = 0.001 ,high= 0.1 , prior= 'uniform' , name = "learning_rate"),
                        space.Integer(low = 5 , high = 150 , name = "num_leaves"),
                        space.Integer(low = 1 ,high = 40 , name = "max_depth"),
                        space.Real( low = 0.0 , high = 1.0, prior = "uniform" ,name ="reg_alpha"),
                        space.Real(low = 0 , high = 1.0, prior= "uniform" , name ="reg_lambda"),
                        space.Integer (low = 1 , high = 100, name ="min_child_samples" ),
                        space.Real( low = 0.3 , high =1.0 ,prior = "uniform" ,name ="subsample"),
                        space.Real( low =0.3 , high = 1.0 , prior = "uniform" , name = "colsample_bytree")
                        ],
        "fixed_params" :{"verbose" : -1 },
        "uses_gpu" : False
    },
   "xgboost": {
        "model_class": xgb.XGBRegressor,
        "param_names": [
            "n_estimators","learning_rate", "max_depth", "subsample", 
            "colsample_bytree", "gamma", "reg_alpha", "reg_lambda"
        ],
        "param_space": [
            space.Integer(low = 1000 , high = 2000 , name ="n_estimators"),
            space.Real(0.001, 0.1, prior='uniform', name="learning_rate"),
            space.Integer(1, 12, name="max_depth"),
            space.Real(0.3, 1.0, prior="uniform", name="subsample"),
            space.Real(0.3, 1.0, prior="uniform", name="colsample_bytree"),
            space.Real(0.0, 5.0, prior="uniform", name="gamma"),
            space.Real(0.0, 1.0, prior="uniform", name="reg_alpha"),
            space.Real(0.0, 1.0, prior="uniform", name="reg_lambda")
        ],
        "fixed_params": {"objective": "reg:squarederror", "n_jobs": -1 , "device":"gpu" , "eval_metric": "rmse" },
        "features": ["RhythmScore", "AudioLoudness", "VocalContent", "AcousticQuality", "InstrumentalScore", "LivePerformanceLikelihood", "MoodScore", "TrackDurationMs"],
        "uses_gpu" : True
    },
    "random_forest": {
        "model_class": RandomForestRegressor,
        "param_names": [
            "n_estimators", "max_depth", "max_features", 
            "min_samples_split", "min_samples_leaf"
        ],
        "param_space": [
            space.Integer(100, 1000, name="n_estimators"),
            space.Integer(3, 20, name="max_depth"),
            space.Real(0.1, 1.0, prior="uniform", name="max_features"),
            space.Integer(2, 20, name="min_samples_split"),
            space.Integer(1, 20, name="min_samples_leaf")
        ],
        "fixed_params": {}, 
       
    },
    "hist_gradient_boosting": {
        "model_class": HistGradientBoostingRegressor,
        "param_names": ["max_iter", "learning_rate", "max_leaf_nodes", "max_depth", "min_samples_leaf", "l2_regularization"],
        "param_space": [
            space.Integer(100, 1000, name="max_iter"),
            space.Real(0.01, 0.1, prior='uniform', name="learning_rate"),
            space.Integer(10, 150, name="max_leaf_nodes"),
            space.Integer(3, 20, name="max_depth"),
            space.Integer(2, 100, name="min_samples_leaf"),
            space.Real(0.0, 1.0, prior="uniform", name="l2_regularization")
        ],
        "fixed_params": {"verbose": 0},
        "features": ["RhythmScore", "AudioLoudness", "VocalContent", "AcousticQuality", "InstrumentalScore", "LivePerformanceLikelihood", "MoodScore", "TrackDurationMs"],
        "uses_gpu":False
    },
    
    "linear_regression": {
        "model_class": LinearRegression,
        "param_names": ["fit_intercept", "algorithm"],
        "param_space": [
            space.Categorical([True, False], name="fit_intercept"),
            space.Categorical(['svd', 'eig', 'qr', 'svd-qr', 'svd-jacobi'], name="algorithm")
        ],
        "fixed_params": {},
        "features": ["RhythmScore", "AudioLoudness", "VocalContent", "AcousticQuality", "InstrumentalScore", "LivePerformanceLikelihood", "MoodScore", "TrackDurationMs"],
        "uses_gpu": True
    },

    "lasso": {
        "model_class": Lasso,
        "param_names": ["alpha", "fit_intercept"],
        "param_space": [
            # Regularization strength is best searched on a log scale
            space.Real(1e-4, 1e2, prior='log-uniform', name="alpha"),
            space.Categorical([True, False], name="fit_intercept")
        ],
        "fixed_params": {},
        "features": ["RhythmScore", "AudioLoudness", "VocalContent", "AcousticQuality", "InstrumentalScore", "LivePerformanceLikelihood", "MoodScore", "TrackDurationMs"],
        "uses_gpu":True
    },

    "ridge": {
        "model_class": Ridge,
        "param_names": ["alpha", "fit_intercept"],
        "param_space": [
            space.Real(1e-4, 1e2, prior='log-uniform', name="alpha"),
            space.Categorical([True, False], name="fit_intercept")
        ],
        "fixed_params": {},
        "features": ["RhythmScore", "AudioLoudness", "VocalContent", "AcousticQuality", "InstrumentalScore", "LivePerformanceLikelihood", "MoodScore", "TrackDurationMs"],
        "uses_gpu": True
    },

    "svm": {
        "model_class": SVR, # SVR is the regressor version of SVM
        "param_names": ["C", "gamma", "kernel"],
        "param_space": [
            # C and gamma are also best searched on a log scale
            space.Real(1e-2, 1e3, prior='log-uniform', name="C"),
            space.Real(1e-4, 1e1, prior='log-uniform', name="gamma"),
            space.Categorical(['rbf', 'linear', 'poly', 'sigmoid'], name="kernel")
        ],
        "fixed_params": {},
        "features": ["RhythmScore", "AudioLoudness", "VocalContent", "AcousticQuality", "InstrumentalScore", "LivePerformanceLikelihood", "MoodScore", "TrackDurationMs"],
        "uses_gpu": True    
        },
    
    "catboost": {
        "model_class": CatBoostRegressor,
        "param_names": [
            "iterations", "learning_rate", "depth", 
            "l2_leaf_reg", "subsample", "colsample_bylevel"
        ],
        "param_space": [
            space.Integer(low= 1000, high = 2000, name="iterations"),
            space.Real(0.01, 0.1, prior='uniform', name="learning_rate"),
            space.Integer(3, 10, name="depth"),
            space.Real(1.0, 10.0, prior='uniform', name="l2_leaf_reg"),
            space.Real(0.5, 1.0, prior='uniform', name="subsample"),
            space.Real(0.5, 1.0, prior='uniform', name="colsample_bylevel")
        ],
        "fixed_params": {
            "verbose": False,
        },
        "features": [
            "RhythmScore", "AudioLoudness", "VocalContent", "AcousticQuality",
            "InstrumentalScore", "LivePerformanceLikelihood", "MoodScore", "TrackDurationMs"
        ],
        "uses_gpu": False
}

}