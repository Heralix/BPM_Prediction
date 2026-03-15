model_parameters={
    "light_gbm":{
              'n_estimators': np.int64(28),
              'learning_rate': 0.21020477004218752,
              'num_leaves': np.int64(5),
              'max_depth': np.int64(3),
              'reg_alpha': 0.12484916736504509, 
              'reg_lambda': 1.0,
              'min_child_samples': np.int64(1),
              'subsample': 0.3,
              'colsample_bytree': 0.8831448632363208,
              "verbose" : -1
        },
    "xgboost":{
            'n_estimators': np.int64(535),
            'learning_rate': 0.01,
            'max_depth': np.int64(3),
            'subsample': 1.0,
            'colsample_bytree': 0.5,
            'gamma': 0.0,
            'reg_alpha': 1.0,
            'reg_lambda': 1.0,
            "objective": "reg:squarederror",
            "n_jobs": -1 ,
            "device":"gpu"
            },
    "random_forest":{
            'n_estimators': np.int64(1000),
            'max_depth': np.int64(6),
            'max_features': 1.0,
            'min_samples_split': np.int64(2),
            'min_samples_leaf': np.int64(20)
            }
}
