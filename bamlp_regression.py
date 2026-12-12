"""Basic BA-MLP regression, in the same style as the original Colab notebook.

Self-contained: only NumPy and scikit-learn are needed (single file).
The classification notebook is adapted to regression by replacing the softmax
output with a linear output and the cross-entropy with the mean squared error.
The Bat Algorithm itself is unchanged.

Usage:
    python bamlp_regression.py
"""
import time

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------- MLP helpers
def relu(Z):
    return np.maximum(0, Z)

def mse_loss(y_true, y_pred):
    return np.mean((y_true.reshape(-1, 1) - y_pred) ** 2)

def fwd(X, w1, b1, w2, b2):
    A1 = relu(X @ w1 + b1)
    A2 = A1 @ w2 + b2          # linear output for regression
    return A1, A2

def predict(X, w1, b1, w2, b2):
    _, A2 = fwd(X, w1, b1, w2, b2)
    return A2.ravel()

def unpack(params, in_d, hid_d, out_d):
    c1, c2, c3 = in_d*hid_d, in_d*hid_d + hid_d, in_d*hid_d + hid_d + hid_d*out_d
    return (params[:c1].reshape(in_d, hid_d), params[c1:c2].reshape(1, hid_d),
            params[c2:c3].reshape(hid_d, out_d), params[c3:].reshape(1, out_d))

def loss_from_params(params, X, y, in_d, hid_d, out_d):
    _, A2 = fwd(X, *unpack(params, in_d, hid_d, out_d))
    return mse_loss(y, A2)


# ------------------------------------------------------------- Bat Algorithm
def bat_train(X_tr, y_tr, in_d, hid_d, out_d,
              n_bats=30, max_it=100, f_min=0.0, f_max=2.0, A0=0.5, r0=0.5):
    """Bat Algorithm for MLP weight optimization (one bat = one weight vector)."""
    n_p = in_d*hid_d + hid_d + hid_d*out_d + out_d
    np.random.seed(42)
    pos = np.random.randn(n_bats, n_p) * 0.1
    vel = np.zeros((n_bats, n_p))
    freq = np.zeros(n_bats)
    loud = np.full(n_bats, A0)
    pr = np.full(n_bats, r0)

    fitness = np.array([loss_from_params(p, X_tr, y_tr, in_d, hid_d, out_d) for p in pos])
    best_pos = pos[fitness.argmin()].copy()
    best_f = fitness.min()
    hist = []

    for it in range(max_it):
        for i in range(n_bats):
            freq[i] = f_min + (f_max - f_min) * np.random.uniform(0, 1)
            vel[i] += (best_pos - pos[i]) * freq[i]
            new_pos = pos[i] + vel[i]
            if np.random.uniform(0, 1) > pr[i]:
                new_pos = best_pos + loud[i] * np.random.randn(n_p)
            new_f = loss_from_params(new_pos, X_tr, y_tr, in_d, hid_d, out_d)
            if new_f < fitness[i] and np.random.uniform(0, 1) < loud[i]:
                pos[i] = new_pos
                fitness[i] = new_f
                loud[i] *= 0.9
                pr[i] = r0 * (1 - np.exp(-0.9 * it))
            if new_f < best_f:
                best_pos = new_pos.copy()
                best_f = new_f

        hist.append(best_f)
        if it % 10 == 0:
            print(f"Iterasi {it:>3}, Loss (MSE): {best_f:.6f}")

    return best_pos, hist


if __name__ == "__main__":
    X, y = load_diabetes(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    sx, sy = StandardScaler().fit(X_tr), StandardScaler().fit(y_tr.reshape(-1, 1))
    X_tr, X_te = sx.transform(X_tr), sx.transform(X_te)
    y_tr_s = sy.transform(y_tr.reshape(-1, 1)).ravel()

    input_dim, hidden_dim, output_dim = X_tr.shape[1], 16, 1
    t0 = time.time()
    best_ba, hist_ba = bat_train(X_tr, y_tr_s, input_dim, hidden_dim, output_dim)
    print(f"\n[Bat+MLP] training time: {time.time() - t0:.2f}s")

    y_pred_s = predict(X_te, *unpack(best_ba, input_dim, hidden_dim, output_dim))
    y_pred = sy.inverse_transform(y_pred_s.reshape(-1, 1)).ravel()
    print("\n=== Bat Algorithm + MLP (regression) ===")
    print(f"RMSE = {np.sqrt(mean_squared_error(y_te, y_pred)):.4f}")
    print(f"MAE  = {mean_absolute_error(y_te, y_pred):.4f}")
    print(f"R2   = {r2_score(y_te, y_pred):.4f}")
