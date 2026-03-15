
import numpy as np
import pandas as pd
import lightgbm as lgb

from typing import List
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold

from dataclasses import dataclass
import model_dispatcher

from skopt import gp_minimize, space

SEED = 42
CV_SEEDS = [42] 

N_FOLDS  = 5
DATA_DIR = "../input/train_featured.parquet"
ID_COL = "id"
TARGET_COL = "BeatsPerMinute"

@dataclass
class CVResult:
    oof : np.ndarray
    test_pred: np.ndarray
    fold_metrics : List[float]
    best_iters : List[int]
    
def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))
def fit_lgbm(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, num_cols: List[str]) -> CVResult:
    params = dict(
        n_estimators=6000,
        learning_rate=0.02,
        num_leaves=127,
        max_depth=-1,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        min_child_samples=25,
        random_state=SEED,
        n_jobs=-1,
    )

    # Preprocessor: median imputation for numeric
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median"))])
    pre = ColumnTransformer([("num", num_pipe, num_cols)], remainder="drop")

    oof_sum = np.zeros(len(X), dtype=float)
    oof_cnt = np.zeros(len(X), dtype=float)
    test_pred = np.zeros(len(X_test), dtype=float)
    fold_metrics = []
    best_iters = []

    for cv_seed in CV_SEEDS:
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=cv_seed)
        for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y), 1):
            print(f"\n[LGBM] Seed {cv_seed} | Fold {fold}")
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

            pre.fit(X_tr, y_tr)
            Xtr = np.asarray(pre.transform(X_tr))
            Xva = np.asarray(pre.transform(X_va))
            Xte = np.asarray(pre.transform(X_test))

            model = lgb.LGBMRegressor(**params)
            model.fit(
                Xtr, y_tr,
                eval_set=[(Xva, y_va)],
                eval_metric="rmse",
                callbacks=[lgb.early_stopping(stopping_rounds=300, verbose=True)],
            )
            bi = int(model.best_iteration_)
            best_iters.append(bi)

            va_pred = model.predict(Xva, num_iteration=bi)
            oof_sum[va_idx] += va_pred
            oof_cnt[va_idx] += 1
            fold_rmse = rmse(y_va, va_pred)
            fold_metrics.append(fold_rmse)
            print(f"[LGBM] RMSE: {fold_rmse:.5f}")

            test_pred += model.predict(Xte, num_iteration=bi) / (N_FOLDS * len(CV_SEEDS))

    oof = oof_sum / np.maximum(oof_cnt, 1)
    print(f"[LGBM] CV RMSE: {rmse(y, oof):.5f}")
    return CVResult(oof, test_pred, fold_metrics, best_iters)

def objective(params, X, y, num_cols , lightgbm_config):
    # Map params
    param_dict = dict(zip(lightgbm_config["param_names"], params))
    param_dict.update(lightgbm_config["fixed_params"])

    oof_preds = np.zeros(len(X))
    for cv_seed in CV_SEEDS:
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=cv_seed)
        for tr_idx, va_idx in kf.split(X, y):
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

            # Preprocess numeric cols
            num_pipe = Pipeline([("imp", SimpleImputer(strategy="median"))])
            pre = ColumnTransformer([("num", num_pipe, num_cols)], remainder="drop")
            pre.fit(X_tr, y_tr)
            Xtr = pd.DataFrame(pre.transform(X_tr), columns=num_cols, index=X_tr.index)
            Xva = pd.DataFrame(pre.transform(X_va), columns=num_cols, index=X_va.index)

            # Train model
            model = lightgbm_config["model_class"](**param_dict)
            model.fit(
                Xtr, y_tr,
                eval_set=[(Xva, y_va)],
                eval_metric="rmse",
                callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False)],
            )
            va_pred = model.predict(Xva, num_iteration=model.best_iteration_)
            oof_preds[va_idx] = va_pred

    score = rmse(y, oof_preds)
    print(f"CV RMSE: {score:.5f}")
    return score

if __name__ == "__main__":
    # Load data
    lightgbm_config = model_dispatcher.models["lightgbm"]
    df = pd.read_parquet(DATA_DIR)
    y = df[TARGET_COL]
    X = df[lightgbm_config["features"]]

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    res = gp_minimize(
        func=lambda p: objective(p, X, y, num_cols , lightgbm_config),
        dimensions=lightgbm_config["param_space"],
        n_calls=35,          # number of evaluations
        n_random_starts=5,   # random initial points
        random_state=SEED
    )

    print("\nBest RMSE:", res.fun)
    print("Best Params:", dict(zip(lightgbm_config["param_names"], res.x)))
    
#Best Params: {'n_estimators': np.int64(5947), 'learning_rate': 0.00412941080286458, 'num_leaves': np.int64(64), 'max_depth': np.int64(29), 'reg_alpha': 0.4506959092288787, 'reg_lambda': 0.2965327320637999, 'min_child_samples': np.int64(53), 'subsample': 0.8296916794693556, 'colsample_bytree': 0.41119539664647564}