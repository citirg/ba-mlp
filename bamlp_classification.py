"""Basic BA-MLP classification, written in the same style as the original Colab notebook.

Self-contained: only NumPy and scikit-learn are needed (single file).
Every bat is one flattened MLP weight vector; the Bat Algorithm minimizes the
categorical cross-entropy of a ReLU hidden layer + softmax output.

Usage:
    python bamlp_classification.py                 # synthetic 3-class data
    python bamlp_classification.py RT_IOT2022.csv  # RT-IoT2022 (paper setup)
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample


# ---------------------------------------------------------------- MLP helpers
def relu(Z):
    return np.maximum(0, Z)

def softmax(Z):
    e = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def ce_loss(y_true, y_pred, n_cls):
    m = y_true.shape[0]
    ohe = np.eye(n_cls)[y_true.astype(int)]
    return -np.sum(ohe * np.log(np.clip(y_pred, 1e-10, 1 - 1e-10))) / m

def fwd(X, w1, b1, w2, b2):
    A1 = relu(X @ w1 + b1)
    A2 = softmax(A1 @ w2 + b2)
    return A1, A2

def predict(X, w1, b1, w2, b2):
    _, A2 = fwd(X, w1, b1, w2, b2)
    return np.argmax(A2, axis=1)

def unpack(params, in_d, hid_d, out_d):
    c1, c2, c3 = in_d*hid_d, in_d*hid_d + hid_d, in_d*hid_d + hid_d + hid_d*out_d
    return (params[:c1].reshape(in_d, hid_d), params[c1:c2].reshape(1, hid_d),
            params[c2:c3].reshape(hid_d, out_d), params[c3:].reshape(1, out_d))

def loss_from_params(params, X, y, in_d, hid_d, out_d, n_cls):
    _, A2 = fwd(X, *unpack(params, in_d, hid_d, out_d))
    return ce_loss(y, A2, n_cls)


# ------------------------------------------------------------- Bat Algorithm
def bat_train(X_tr, y_tr, in_d, hid_d, out_d, n_cls,
              n_bats=30, max_it=100, f_min=0.0, f_max=2.0, A0=0.5, r0=0.5):
    """Bat Algorithm for MLP weight optimization (one bat = one weight vector)."""
    n_p = in_d*hid_d + hid_d + hid_d*out_d + out_d
    np.random.seed(42)
    pos = np.random.randn(n_bats, n_p) * 0.1
    vel = np.zeros((n_bats, n_p))
    freq = np.zeros(n_bats)
    loud = np.full(n_bats, A0)   # loudness per bat
    pr = np.full(n_bats, r0)     # pulse rate per bat

    fitness = np.array([loss_from_params(p, X_tr, y_tr, in_d, hid_d, out_d, n_cls) for p in pos])
    best_pos = pos[fitness.argmin()].copy()
    best_f = fitness.min()
    hist = []

    for it in range(max_it):
        for i in range(n_bats):
            # 1. frequency
            beta = np.random.uniform(0, 1)
            freq[i] = f_min + (f_max - f_min) * beta
            # 2. velocity and position
            vel[i] += (best_pos - pos[i]) * freq[i]
            new_pos = pos[i] + vel[i]
            # 3. local search around the best bat
            if np.random.uniform(0, 1) > pr[i]:
                new_pos = best_pos + loud[i] * np.random.randn(n_p)
            # 4. evaluation and acceptance (better AND rand < loudness)
            new_f = loss_from_params(new_pos, X_tr, y_tr, in_d, hid_d, out_d, n_cls)
            if new_f < fitness[i] and np.random.uniform(0, 1) < loud[i]:
                pos[i] = new_pos
                fitness[i] = new_f
                loud[i] *= 0.9                       # loudness decreases
                pr[i] = r0 * (1 - np.exp(-0.9 * it))  # pulse rate increases
            # 5. global best
            if new_f < best_f:
                best_pos = new_pos.copy()
                best_f = new_f

        hist.append(best_f)
        if it % 10 == 0:
            print(f"Iterasi {it:>3}, Loss: {best_f:.6f}")

    return best_pos, hist


# --------------------------------------------------------------------- data
def load_rt_iot2022(csv_path, max_samples=2000):
    """Same preprocessing as the notebook: 3 classes, <=2000 samples/class,
    stratified 80/20 split, one-hot 'service', standardized numeric features."""
    attack_types = ["Thing_Speak", "DOS_SYN_Hping", "ARP_poisioning"]  # dataset spelling
    features = ["service", "flow_pkts_per_sec", "fwd_init_window_size",
                "bwd_init_window_size", "flow_SYN_flag_count", "fwd_pkts_payload.avg",
                "bwd_pkts_payload.avg", "flow_duration", "fwd_pkts_tot"]
    data = pd.read_csv(csv_path)
    data = data[data["Attack_type"].isin(attack_types)][features + ["Attack_type"]].dropna()
    X, y = data.drop(columns=["Attack_type"]), data["Attack_type"]

    X_parts, y_parts = [], []
    for at in attack_types:
        Xa, ya = X[y == at], y[y == at]
        if len(Xa) > max_samples:
            Xa, ya = resample(Xa, ya, n_samples=max_samples, random_state=42)
        X_parts.append(Xa)
        y_parts.append(ya)
    Xb, yb = pd.concat(X_parts), pd.concat(y_parts)
    label_map = {at: i for i, at in enumerate(attack_types)}
    yb = yb.map(label_map)

    X_tr, X_te, y_tr, y_te = train_test_split(Xb, yb, test_size=0.2, random_state=42, stratify=yb)
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    num = [c for c in features if c != "service"]
    sc = StandardScaler()
    X_tr = np.hstack([sc.fit_transform(X_tr[num]), ohe.fit_transform(X_tr[["service"]])])
    X_te = np.hstack([sc.transform(X_te[num]), ohe.transform(X_te[["service"]])])
    return X_tr, X_te, y_tr.values, y_te.values, attack_types


def load_synthetic():
    X, y = make_classification(n_samples=1500, n_features=9, n_informative=6,
                               n_classes=3, random_state=7)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    sc = StandardScaler().fit(X_tr)
    return sc.transform(X_tr), sc.transform(X_te), y_tr, y_te, ["class_0", "class_1", "class_2"]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        X_tr, X_te, y_tr, y_te, names = load_rt_iot2022(sys.argv[1])
    else:
        X_tr, X_te, y_tr, y_te, names = load_synthetic()

    n_classes = len(names)
    input_dim, hidden_dim, output_dim = X_tr.shape[1], 128, n_classes

    t0 = time.time()
    best_ba, hist_ba = bat_train(X_tr, y_tr, input_dim, hidden_dim, output_dim, n_classes)
    print(f"\n[Bat+MLP] training time: {time.time() - t0:.2f}s, final loss: {hist_ba[-1]:.4f}")

    y_pred = predict(X_te, *unpack(best_ba, input_dim, hidden_dim, output_dim))
    print("\n=== Bat Algorithm + MLP ===")
    print(classification_report(y_te, y_pred, target_names=names, digits=4))
    print(confusion_matrix(y_te, y_pred))
