#!/usr/bin/env python3
"""Feature-engineer and model hang_time with tuned regressors and CV.

Produces a short report to stdout with CV and holdout R2 scores.
"""
import csv
import os
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import randint, uniform

BASE = os.path.dirname(os.path.abspath(__file__))
IN_FILE = os.path.join(BASE, 'average_speeds.csv')

def parse_vector(s):
    s = s.strip()
    if s.startswith('[') and s.endswith(']'):
        inner = s[1:-1]
        parts = [p.strip() for p in inner.split(',') if p.strip()]
        return [int(float(p)) for p in parts]
    return []

def longest_run(vec):
    maxr = 0
    cur = 0
    for x in vec:
        if x:
            cur += 1
            if cur > maxr: maxr = cur
        else:
            cur = 0
    return maxr

def num_transitions(vec):
    t = 0
    for i in range(1, len(vec)):
        if vec[i] != vec[i-1]:
            t += 1
    return t

def build_features(vectors):
    # vectors: list of lists
    # Ensure a rectangular array: pad shorter vectors with zeros
    max_len = max(len(v) for v in vectors)
    arr = np.zeros((len(vectors), max_len), dtype=int)
    for i, v in enumerate(vectors):
        arr[i, :len(v)] = v
    sums = arr.sum(axis=1)
    props = sums / arr.shape[1]
    longest = np.array([longest_run(v) for v in vectors])
    transitions = np.array([num_transitions(v) for v in vectors])
    mean_block = np.where(sums==0, 0, sums/(transitions+1))
    # PCA on raw vector
    pca = PCA(n_components=min(3, arr.shape[1]))
    pcs = pca.fit_transform(arr)
    feat = np.column_stack([sums, props, longest, transitions, mean_block, pcs])
    return feat

def load_data():
    X_vec = []
    hang = []
    aux = []
    avg_speeds = []
    with open(IN_FILE, newline='') as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        for row in reader:
            if not row: continue
            try:
                vec = parse_vector(row[1])
                avg_sp = float(row[2])
                hang_time = float(row[4])
                num_in = int(float(row[5]))
                num_out = int(float(row[6]))
                frac = num_out / num_in if num_in>0 else 0.0
            except Exception:
                continue
            X_vec.append(vec)
            avg_speeds.append(avg_sp)
            hang.append(hang_time)
            aux.append([num_in, num_out, frac])
    X_feat = build_features(X_vec)
    X_aux = np.array(aux)
    avg_speeds = np.array(avg_speeds).reshape(-1,1)
    # include avg_speed as an additional aux feature later
    X_aux = np.hstack([X_aux, avg_speeds])
    return X_feat, X_aux, np.array(hang)

def try_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results = {}

    # Random Forest randomized search
    rf = RandomForestRegressor(random_state=42)
    param_dist = {
        'n_estimators': randint(100, 500),
        'max_depth': randint(3, 20),
        'min_samples_split': randint(2, 10),
        'min_samples_leaf': randint(1, 6)
    }
    rs = RandomizedSearchCV(rf, param_dist, n_iter=20, cv=5, scoring='r2', random_state=42, n_jobs=-1)
    rs.fit(X_train, y_train)
    best_rf = rs.best_estimator_
    cv_scores = cross_val_score(best_rf, X, y, cv=5, scoring='r2')
    preds = best_rf.predict(X_test)
    results['rf'] = (rs.best_params_, cv_scores.mean(), cv_scores.std(), r2_score(y_test, preds), mean_squared_error(y_test, preds))

    # HistGradientBoosting (fast)
    try:
        hgb = HistGradientBoostingRegressor(random_state=42)
        param_dist2 = {
            'max_iter': randint(100, 500),
            'max_leaf_nodes': randint(10, 50),
            'learning_rate': uniform(0.01, 0.5)
        }
        rs2 = RandomizedSearchCV(hgb, param_dist2, n_iter=20, cv=5, scoring='r2', random_state=42, n_jobs=-1)
        rs2.fit(X_train, y_train)
        best_hgb = rs2.best_estimator_
        cv_scores = cross_val_score(best_hgb, X, y, cv=5, scoring='r2')
        preds = best_hgb.predict(X_test)
        results['hgb'] = (rs2.best_params_, cv_scores.mean(), cv_scores.std(), r2_score(y_test, preds), mean_squared_error(y_test, preds))
    except Exception:
        results['hgb'] = None

    # MLP with scaled inputs and y-scaling
    pipe = Pipeline([('scaler', StandardScaler()), ('mlp', MLPRegressor(hidden_layer_sizes=(64,32), activation='relu', max_iter=2000, early_stopping=True, random_state=42))])
    param_dist3 = {
        'mlp__alpha': uniform(1e-5, 1e-2),
        'mlp__learning_rate_init': uniform(1e-4, 5e-3)
    }
    rs3 = RandomizedSearchCV(pipe, param_dist3, n_iter=20, cv=5, scoring='r2', random_state=42, n_jobs=-1)
    # scale y
    from sklearn.preprocessing import StandardScaler as YS
    y_scaler = YS()
    y_train_s = y_scaler.fit_transform(y_train.reshape(-1,1)).ravel()
    rs3.fit(X_train, y_train_s)
    best_mlp = rs3.best_estimator_
    # cross-val in scaled y space
    cvs = cross_val_score(best_mlp, X, y_scaler.transform(y.reshape(-1,1)).ravel(), cv=5, scoring='r2')
    preds_s = best_mlp.predict(X_test)
    preds = y_scaler.inverse_transform(preds_s.reshape(-1,1)).ravel()
    results['mlp'] = (rs3.best_params_, cvs.mean(), cvs.std(), r2_score(y_test, preds), mean_squared_error(y_test, preds))

    return results

def main():
    X_feat, X_aux, y = load_data()
    print('Loaded', X_feat.shape[0], 'rows, feature dim', X_feat.shape[1])

    # quick stats on target
    print('\nHang time stats: mean={:.4f}, std={:.4f}, min={:.4f}, max={:.4f}'.format(np.mean(y), np.std(y), np.min(y), np.max(y)))

    # try log transform as well
    y_log = np.log1p(y - np.min(y)) if np.min(y) <= 0 else np.log1p(y)
    print('Using log1p-transformed hang_time as alternative target (to reduce skew).')

    # Try vector-based features
    print('\n== Vector features only (raw target) ==')
    res = try_models(X_feat, y)
    for k,v in res.items():
        if v is None: continue
        params, cvm, cvs, r2t, mse = v
        print(f"{k}: CV R2={cvm:.4f} ±{cvs:.4f}, test R2={r2t:.4f}, MSE={mse:.6g}, best_params={params}")

    # Also run on log-transformed target
    print('\n== Vector features only (log-transformed target) ==')
    res_log = try_models(X_feat, y_log)
    for k,v in res_log.items():
        if v is None: continue
        params, cvm, cvs, r2t, mse = v
        print(f"{k} (log target): CV R2={cvm:.4f} ±{cvs:.4f}, test R2={r2t:.4f}, MSE={mse:.6g}, best_params={params}")

    # Try vector + auxiliary (raw)
    print('\n== Vector + auxiliary features ==')
    X_full = np.hstack([X_feat, X_aux])
    res2 = try_models(X_full, y)
    for k,v in res2.items():
        if v is None: continue
        params, cvm, cvs, r2t, mse = v
        print(f"{k}: CV R2={cvm:.4f} ±{cvs:.4f}, test R2={r2t:.4f}, MSE={mse:.6g}, best_params={params}")

    # Try vector + auxiliary (log)
    print('\n== Vector + auxiliary features (log-transformed target) ==')
    res2_log = try_models(X_full, y_log)
    for k,v in res2_log.items():
        if v is None: continue
        params, cvm, cvs, r2t, mse = v
        print(f"{k} (log target): CV R2={cvm:.4f} ±{cvs:.4f}, test R2={r2t:.4f}, MSE={mse:.6g}, best_params={params}")

if __name__ == '__main__':
    main()
