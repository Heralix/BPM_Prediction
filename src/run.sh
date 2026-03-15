python3 optimize_models.py --model_class xgboost
python3 optimize_models.py --model_class catboost

#Model class  lightgbm
#best_params are {'n_estimators': np.int64(2000), 'learning_rate': 0.001, 'num_leaves': np.int64(49), 'max_depth': np.int64(40), 'reg_alpha': 0.0, 'reg_lambda': 0.0, 'min_child_samples': np.int64(87), 'subsample': 1.0, 'colsample_bytree': 0.3}
#Lowest rmse is 26.459289799117233

#Model class  xgboost
#best_params are {'n_estimators': np.int64(2000), 'learning_rate': 0.001, 'max_depth': np.int64(7), 'subsample': 0.8912861668770491, 'colsample_bytree': 0.3, 'gamma': 2.8750668463516815, 'reg_alpha': 0.46101956349270357, 'reg_lambda': 0.0}