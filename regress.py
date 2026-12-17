import numpy as np
import csv
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score

IN_FILE = 'average_speeds.csv'

# Read data
X = []
avg_speeds = []
strict_speeds = []
hang_times = []
fractionTraversed = []
numEntered = []
numExited = []
with open(IN_FILE, newline='') as fh:
    reader = csv.reader(fh)
    header = next(reader, None)
    for row in reader:
        if not row:
            continue
        try:
            vector_rep = [float(x) for x in row[1].strip('[]').split(',')]
            avg_speed = float(row[2])
            strict_speed = float(row[3])
            hang_time = float(row[4])
            num_in_pore = int(float(row[5]))
            num_exited = int(float(row[6]))
        except Exception:
            continue
        X.append(vector_rep)
        avg_speeds.append(avg_speed)
        strict_speeds.append(strict_speed)
        hang_times.append(hang_time)
        numEntered.append(num_in_pore)
        numExited.append(num_exited)
        fractionTraversed.append(num_exited / num_in_pore if num_in_pore > 0 else 0.0)

X = np.array(X)
avg_speeds = np.array(avg_speeds)
strict_speeds = np.array(strict_speeds)
hang_times = np.array(hang_times)
fractionTraversed = np.array(fractionTraversed)
numEntered = np.array(numEntered)
numExited = np.array(numExited)

# single train/test split used for all targets
X_train_full, X_test_full = train_test_split(X, test_size=0.2, random_state=42)

print('Training/testing split created:', X_train_full.shape, X_test_full.shape)

def evaluate_model(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    return preds, mse, r2

def run_regressors(X_train, X_test, y_train, y_test):
    results = {}

    # Linear Regression (no regularization)
    lr = LinearRegression()
    results['linear'] = evaluate_model(lr, X_train, y_train, X_test, y_test)

    # Ridge with built-in CV for alpha
    ridge = RidgeCV(alphas=np.logspace(-4, 4, 13), cv=5)
    results['ridge'] = evaluate_model(ridge, X_train, y_train, X_test, y_test)

    # Lasso with cross-validated alpha
    lasso = LassoCV(alphas=None, cv=5, max_iter=5000)
    results['lasso'] = evaluate_model(lasso, X_train, y_train, X_test, y_test)

    # Random Forest (handles non-linearities well)
    rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    results['random_forest'] = evaluate_model(rf, X_train, y_train, X_test, y_test)

    # Neural network: scale inputs and use early stopping
    nn = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,32), activation='relu', solver='adam', alpha=1e-3, early_stopping=True, validation_fraction=0.1, learning_rate_init=1e-3, max_iter=2000, random_state=42))
    # scale y for NN training to stabilize optimization, then inverse-transform predictions
    from sklearn.preprocessing import StandardScaler as YScaler
    y_scaler = YScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    nn.fit(X_train, y_train_scaled)
    preds_scaled = nn.predict(X_test)
    preds = y_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    results['nn'] = (preds, mse, r2)

    return results

# helper to run for each target
def run_all_targets(include_aux_features=False):
    # optionally augment X with auxiliary observed features (hang time, entries, fraction) when predicting others
    aux = np.column_stack([hang_times, numEntered, numExited, fractionTraversed]) if include_aux_features else None

    def make_X(base, aux):
        if aux is None:
            return base
        return np.hstack([base, aux.reshape(base.shape[0], -1)])

    targets = {
        'avg_speed': avg_speeds,
        'strict_speed': strict_speeds,
        'hang_time': hang_times,
        'fraction_traversed': fractionTraversed,
        'num_entered': numEntered,
        'num_exited': numExited,
    }

    all_results = {}
    for name, y in targets.items():
        # build X (vectors only)
        X_full = X
        # avoid leaking the target into features
        if include_aux_features and name in ('avg_speed', 'strict_speed'):
            # include hang_time and traversal info as extra features for speed prediction
            X_full = np.hstack([X, aux])

        # split corresponding y using the same indices as X_train_full/X_test_full
        # get mask indices
        from sklearn.model_selection import train_test_split
        # To ensure same split, use the random_state and test_size
        X_train, X_test, y_train, y_test = train_test_split(X_full, y, test_size=0.2, random_state=42)

        results = run_regressors(X_train, X_test, y_train, y_test)
        all_results[name] = results
        print(f"Results for {name}:")
        for k, (preds, mse, r2) in results.items():
            print(f"  {k}: MSE={mse:.6g}, R2={r2:.6g}")

    return all_results

print('Running regressions using vector features only...')
res_basic = run_all_targets(include_aux_features=False)

print('\nRunning regressions including auxiliary features for speed targets...')
res_aug = run_all_targets(include_aux_features=True)

print('\nDone.')
