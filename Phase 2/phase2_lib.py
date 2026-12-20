"""AID427 Phase 2 library.

From-scratch implementations used by Phase2_Modeling.ipynb:
  data      : Phase 1 preprocessing and split (reproduced exactly), target encoder
  clustering: fuzzy c-means, self-organising map
  reduction : SNE
  models    : RBF network, LVQ (LVQ1 / LVQ2.1 / GLVQ), ANFIS, Elman network
  search    : random search, GA, PSO, DE, GWO, hybrid PSO-GWO
"""
import os
import time

import numba as nb
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

RS = 42
CLASS_NAMES = ["Low", "Medium", "High"]
N_CLASSES = 3
MD_COLS = [f"MarkDown{i}" for i in range(1, 6)]
FEATURES = ["Store", "Dept", "Size", "Type_A", "Type_B", "Type_C", "IsHoliday",
            "Temperature", "Fuel_Price", *MD_COLS, "MarkDown_Available", "CPI", "Unemployment",
            "Year", "Month", "Week", "Day", "Days_to_Thanksgiving", "Days_to_Christmas",
            "SuperBowl", "LaborDay"]
ENC_COLS = ["Dept_enc", "Store_enc", "StoreDept_enc", "Season_enc"]
ENC_FEATURES = ENC_COLS + [f for f in FEATURES if f not in ("Store", "Dept")]
# columns that change from week to week and are known per store-week
WEEKLY = [f for f in FEATURES if f not in ("Store", "Dept", "Size", "Type_A", "Type_B", "Type_C")]


# --------------------------------------------------------------------------- data
def find_data_dir():
    for d in ("Datasets", os.path.join("..", "Datasets"), os.path.join("..", "..", "last", "Datasets")):
        if os.path.exists(os.path.join(d, "train.csv")):
            return d
    raise FileNotFoundError("Put the Kaggle Walmart train/features/stores CSV files in ./Datasets")


def load_data(data_dir=None):
    """Same merge, target and 25 features as Phase 1 (Modeling.ipynb, sections 2-3)."""
    data_dir = data_dir or find_data_dir()
    tr = pd.read_csv(os.path.join(data_dir, "train.csv"), parse_dates=["Date"])
    fe = pd.read_csv(os.path.join(data_dir, "features.csv"), parse_dates=["Date"])
    st = pd.read_csv(os.path.join(data_dir, "stores.csv"))
    df = (tr.merge(fe.drop(columns="IsHoliday"), on=["Store", "Date"], how="left")
            .merge(st, on="Store", how="left"))
    t1, t2 = df["Weekly_Sales"].quantile([1 / 3, 2 / 3])
    df["Sales_Class"] = np.select([df["Weekly_Sales"] <= t1, df["Weekly_Sales"] <= t2], [0, 1], 2)
    thanks = {2010: "2010-11-26", 2011: "2011-11-25", 2012: "2012-11-23"}
    xmas = {2010: "2010-12-31", 2011: "2011-12-30", 2012: "2012-12-28"}
    df["Year"], df["Month"] = df["Date"].dt.year, df["Date"].dt.month
    df["Week"], df["Day"] = df["Date"].dt.isocalendar().week.astype(int), df["Date"].dt.day
    df["Days_to_Thanksgiving"] = (pd.to_datetime(df["Year"].map(thanks)) - df["Date"]).dt.days
    df["Days_to_Christmas"] = (pd.to_datetime(df["Year"].map(xmas)) - df["Date"]).dt.days
    df["SuperBowl"] = df["Date"].isin(pd.to_datetime(["2010-02-12", "2011-02-11", "2012-02-10"])).astype(int)
    df["LaborDay"] = df["Date"].isin(pd.to_datetime(["2010-09-10", "2011-09-09", "2012-09-07"])).astype(int)
    df["MarkDown_Available"] = df[MD_COLS].notna().any(axis=1).astype(int)
    df[MD_COLS] = df[MD_COLS].fillna(0).clip(lower=0)
    for c in MD_COLS:
        df[c] = df[c].clip(upper=df[c].quantile(0.995))
    df["IsHoliday"] = df["IsHoliday"].astype(int)
    df = pd.concat([df, pd.get_dummies(df["Type"], prefix="Type").astype(int)], axis=1)
    return df, (float(t1), float(t2))


def phase1_split(df):
    """The identical 100k sample and 80/20 split used in Phase 1 (seed 42)."""
    model_df, _ = train_test_split(df, train_size=100_000, stratify=df["Sales_Class"], random_state=RS)
    y = model_df["Sales_Class"].values
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=RS)
    return model_df.reset_index(drop=True), tr, te


class TargetEncoder3:
    """Leakage-safe ordinal target encoding of Dept, Store, Store x Dept and season.

    Each identifier is replaced by the smoothed mean class index (0/1/2) of its
    training rows. Season_enc is the smoothed mean residual of the class index around
    the Store x Dept level for each Dept x Week-of-year cell, i.e. whether a department
    usually runs above or below its own level in that week. Training rows are encoded out-of-fold, so a row never sees its
    own label; other rows use statistics of the whole training set.
    """

    def __init__(self, m=10.0, n_folds=5, seed=RS):
        self.m, self.n_folds, self.seed = m, n_folds, seed

    def _stats(self, X, y):
        d = pd.DataFrame({"s": X["Store"].values, "d": X["Dept"].values, "y": y.astype(float)})
        prior = d["y"].mean()

        def smooth(keys, base):
            g = d.groupby(keys)["y"].agg(["sum", "count"])
            b = prior if base is None else base(g.index)
            return (g["sum"] + self.m * b) / (g["count"] + self.m)
        dept = smooth("d", None)
        store = smooth("s", None)
        pair = smooth(["s", "d"], lambda ix: dept.reindex(ix.get_level_values(1)).values)
        ix = pd.MultiIndex.from_arrays([d["s"], d["d"]])
        g = (pd.DataFrame({"d": d["d"], "w": X["Week"].astype(int).values,
                           "r": d["y"].values - pair.reindex(ix).values})
             .groupby(["d", "w"])["r"].agg(["sum", "count"]))
        season = g["sum"] / (g["count"] + self.m)
        return prior, dept, store, pair, season

    @staticmethod
    def _apply(X, stats):
        prior, dept, store, pair, season = stats
        e_d = X["Dept"].map(dept).fillna(prior).values
        e_s = X["Store"].map(store).fillna(prior).values
        ix = pd.MultiIndex.from_arrays([X["Store"].astype(int), X["Dept"].astype(int)])
        e_p = pair.reindex(ix).values
        iw = pd.MultiIndex.from_arrays([X["Dept"].astype(int), X["Week"].astype(int)])
        e_w = np.nan_to_num(season.reindex(iw).values)
        return np.column_stack([e_d, e_s, np.where(np.isnan(e_p), e_d, e_p), e_w])

    def _frame(self, X, E):
        out = X.drop(columns=["Store", "Dept"]).copy()
        for i, c in enumerate(ENC_COLS):
            out[c] = E[:, i]
        return out[ENC_FEATURES].astype(float)

    def fit_transform(self, X, y):
        X = X.astype({"Store": int, "Dept": int})
        self.stats_ = self._stats(X, y)
        E = np.zeros((len(X), len(ENC_COLS)))
        for a, b in StratifiedKFold(self.n_folds, shuffle=True, random_state=self.seed).split(X, y):
            E[b] = self._apply(X.iloc[b], self._stats(X.iloc[a], y[a]))
        return self._frame(X, E)

    def transform(self, X):
        X = X.astype({"Store": int, "Dept": int})
        return self._frame(X, self._apply(X, self.stats_))


def prepare(Xtr, ytr, Xte, encoding):
    """Encode (optional) and standardise; everything is fitted on the training part only."""
    if encoding == "encoded":
        enc = TargetEncoder3()
        Xtr, Xte = enc.fit_transform(Xtr, ytr), enc.transform(Xte)
    sc = StandardScaler().fit(Xtr.values)
    return sc.transform(Xtr.values).astype(np.float32), sc.transform(Xte.values).astype(np.float32)


def relevance(X, y, n=10_000, seed=RS):
    """Mutual information of every column with the class, scaled to a maximum of 1."""
    i = np.random.RandomState(seed).choice(len(X), min(n, len(X)), replace=False)
    mi = mutual_info_classif(X[i], y[i], random_state=seed)
    return np.maximum(mi / max(mi.max(), 1e-12), 1e-4)


# --------------------------------------------------------------------- evaluation
def scores(y, proba):
    p = proba.argmax(1)
    acc = accuracy_score(y, p)
    return {"Accuracy": acc, "Error rate": 1 - acc,
            "Precision": precision_score(y, p, average="macro", zero_division=0),
            "Recall": recall_score(y, p, average="macro"),
            "F1": f1_score(y, p, average="macro"),
            "ROC-AUC": roc_auc_score(y, proba, multi_class="ovr", average="macro")}


def _normalise(S):
    S = np.clip(S, 1e-6, None)
    return S / S.sum(1, keepdims=True)


def sq_dists(A, B):
    D = (A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T
    return np.maximum(D, 0)


# --------------------------------------------------------------------- clustering
def fuzzy_cmeans(X, c=3, m=2.0, max_iter=300, tol=1e-5, seed=RS):
    """Bezdek fuzzy c-means. Returns centres, membership matrix, objective history."""
    U = np.random.RandomState(seed).dirichlet(np.ones(c), len(X))
    hist = []
    for _ in range(max_iter):
        W = U ** m
        V = W.T @ X / W.sum(0)[:, None]
        D = np.maximum(sq_dists(X, V), 1e-12)
        hist.append(float((W * D).sum()))
        inv = D ** (-1 / (m - 1))
        U_new = inv / inv.sum(1, keepdims=True)
        done = np.abs(U_new - U).max() < tol
        U = U_new
        if done:
            break
    return V, U, hist


@nb.njit(cache=True)
def _som_train(X, W, grid, order, lr0, sig0):
    T = len(order)
    qe = np.zeros(T)
    for t in range(T):
        f = t / T
        lr = lr0 * (0.01 / lr0) ** f
        sig = sig0 * (0.5 / sig0) ** f
        x = X[order[t]]
        best, bmu = 1e300, 0
        for k in range(W.shape[0]):
            d = 0.0
            for j in range(X.shape[1]):
                d += (x[j] - W[k, j]) ** 2
            if d < best:
                best, bmu = d, k
        qe[t] = np.sqrt(best)
        for k in range(W.shape[0]):
            g = (grid[k, 0] - grid[bmu, 0]) ** 2 + (grid[k, 1] - grid[bmu, 1]) ** 2
            h = lr * np.exp(-g / (2 * sig * sig))
            if h > 1e-5:
                for j in range(X.shape[1]):
                    W[k, j] += h * (x[j] - W[k, j])
    return qe


class SOM:
    """Kohonen map with online competitive learning and a shrinking Gaussian neighbourhood."""

    def __init__(self, rows=12, cols=12, epochs=20, lr=0.5, seed=RS):
        self.rows, self.cols, self.epochs, self.lr, self.seed = rows, cols, epochs, lr, seed

    def fit(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        r = np.random.RandomState(self.seed)
        self.grid_ = np.array([(i, j) for i in range(self.rows) for j in range(self.cols)], float)
        self.W_ = X[r.choice(len(X), self.rows * self.cols, replace=False)].copy()
        order = np.concatenate([r.permutation(len(X)) for _ in range(self.epochs)])
        qe = _som_train(X, self.W_, self.grid_, order, self.lr, max(self.rows, self.cols) / 2)
        self.qe_curve_ = qe.reshape(self.epochs, -1).mean(1)
        D = sq_dists(X, self.W_)
        two = np.argsort(D, 1)[:, :2]
        self.bmu_ = two[:, 0]
        self.quantisation_error_ = float(np.sqrt(D.min(1)).mean())
        gap = np.abs(self.grid_[two[:, 0]] - self.grid_[two[:, 1]]).max(1)
        self.topographic_error_ = float((gap > 1).mean())
        return self

    def u_matrix(self):
        W = self.W_.reshape(self.rows, self.cols, -1)
        U = np.zeros((self.rows, self.cols))
        for i in range(self.rows):
            for j in range(self.cols):
                nbrs = [(i + a, j + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))
                        if 0 <= i + a < self.rows and 0 <= j + b < self.cols]
                U[i, j] = np.mean([np.linalg.norm(W[i, j] - W[p]) for p in nbrs])
        return U


# ---------------------------------------------------------------------- reduction
def sne(X, perplexity=30.0, n_iter=600, lr=0.1, seed=RS):
    """Original asymmetric SNE (Hinton & Roweis 2002); same settings as Phase 1."""
    r = np.random.RandomState(seed)
    n = len(X)
    D = sq_dists(X, X)
    P, logU = np.zeros((n, n)), np.log(perplexity)
    for i in range(n):
        lo, hi, beta = 0.0, np.inf, 1.0
        Di = np.delete(D[i], i)
        Di = Di - Di.min()
        for _ in range(60):
            p = np.exp(-Di * beta)
            sp = p.sum()
            H = np.log(sp) + beta * (Di * p).sum() / sp
            if abs(H - logU) < 1e-5:
                break
            if H > logU:
                lo, beta = beta, (beta * 2 if hi == np.inf else (beta + hi) / 2)
            else:
                hi, beta = beta, (beta + lo) / 2
        P[i, np.arange(n) != i] = p / sp
    Y = r.normal(0, 1e-2, (n, 2))
    vel = np.zeros_like(Y)
    for it in range(n_iter):
        Q = np.exp(-sq_dists(Y, Y))
        np.fill_diagonal(Q, 0)
        Q /= Q.sum(1, keepdims=True) + 1e-12
        M = (P - Q) + (P - Q).T
        grad = np.clip(2 * (M.sum(1, keepdims=True) * Y - M @ Y), -10, 10)
        vel = (0.5 if it < 250 else 0.8) * vel - lr * grad
        Y += vel
    return Y


# ------------------------------------------------------------------------- models
class RBFNet(BaseEstimator, ClassifierMixin):
    """Gaussian RBF network: k-means centres, ridge least-squares output layer.

    n_centers : hidden units
    width     : sigma as a multiple of the mean distance between a centre and its nearest centres
    alpha     : ridge penalty per training row
    gamma     : relevance exponent; feature j is scaled by MI_j ** gamma (0 = plain Euclidean)
    """

    def __init__(self, n_centers=50, width=1.0, alpha=1e-6, gamma=0.0, seed=RS):
        self.n_centers, self.width, self.alpha, self.gamma, self.seed = n_centers, width, alpha, gamma, seed

    def _phi(self, Z):
        H = np.exp(-sq_dists(Z, self.C_) / (2 * self.sigma_[None] ** 2))
        return np.hstack([H, np.ones((len(Z), 1), H.dtype)])

    def fit(self, X, y, rel=None):
        rel = relevance(X, y) if rel is None else rel
        self.s_ = (rel ** self.gamma).astype(np.float32)
        Z = X * self.s_
        km = MiniBatchKMeans(int(self.n_centers), batch_size=2048, n_init=1, max_iter=30,
                             random_state=self.seed).fit(Z)
        self.C_ = km.cluster_centers_.astype(np.float32)
        D = np.sqrt(sq_dists(self.C_, self.C_))
        np.fill_diagonal(D, np.inf)
        p = min(5, len(D) - 1)
        near = np.sort(D, 1)[:, :p].mean(1)
        self.sigma_ = np.maximum(self.width * near, 1e-3).astype(np.float32)
        k = len(self.C_) + 1
        A, B, T = np.zeros((k, k)), np.zeros((k, N_CLASSES)), np.eye(N_CLASSES)[y]
        for i in range(0, len(Z), 10_000):
            H = self._phi(Z[i:i + 10_000]).astype(np.float64)
            A += H.T @ H
            B += H.T @ T[i:i + 10_000]
        self.W_ = np.linalg.solve(A + (self.alpha * len(Z) + 1e-9) * np.eye(k), B)
        self.classes_ = np.arange(N_CLASSES)
        return self

    def predict_proba(self, X):
        Z = X * self.s_
        return _normalise(np.vstack([self._phi(Z[i:i + 10_000]) @ self.W_ for i in range(0, len(Z), 10_000)]))

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


@nb.njit(cache=True)
def _lvq_train(X, y, P, c, order, lr0, kind, window):
    """kind 0 = LVQ1, 1 = LVQ2.1, 2 = GLVQ. Learning rate decays linearly to zero."""
    T, K, d = len(order), P.shape[0], X.shape[1]
    s = (1 - window) / (1 + window)
    for t in range(T):
        i = order[t]
        lr = lr0 * (1 - t / T)
        dp, dm, kp, km = 1e300, 1e300, 0, 0
        for k in range(K):
            q = 0.0
            for j in range(d):
                q += (X[i, j] - P[k, j]) ** 2
            if c[k] == y[i]:
                if q < dp:
                    dp, kp = q, k
            elif q < dm:
                dm, km = q, k
        if kind == 0:
            if dp <= dm:
                for j in range(d):
                    P[kp, j] += lr * (X[i, j] - P[kp, j])
            else:
                for j in range(d):
                    P[km, j] -= lr * (X[i, j] - P[km, j])
        elif kind == 1:
            a, b = np.sqrt(dp) + 1e-12, np.sqrt(dm) + 1e-12
            if min(a / b, b / a) > s:
                for j in range(d):
                    P[kp, j] += lr * (X[i, j] - P[kp, j])
                    P[km, j] -= lr * (X[i, j] - P[km, j])
        else:
            tot = dp + dm + 1e-12
            mu = (dp - dm) / tot
            f = 1 / (1 + np.exp(-4 * mu))
            g = 4 * f * (1 - f) * 4
            up, um = lr * g * dm / tot ** 2, lr * g * dp / tot ** 2
            up, um = min(up, 0.5), min(um, 0.5)
            for j in range(d):
                P[kp, j] += up * (X[i, j] - P[kp, j])
                P[km, j] -= um * (X[i, j] - P[km, j])


LVQ_KINDS = ["LVQ1", "LVQ2.1", "GLVQ"]


class LVQ(BaseEstimator, ClassifierMixin):
    """Learning vector quantisation; prototypes start at per-class k-means centres."""

    def __init__(self, n_proto=10, lr=0.003, epochs=10, gamma=0.0, kind="LVQ1", window=0.2, seed=RS):
        self.n_proto, self.lr, self.epochs = n_proto, lr, epochs
        self.gamma, self.kind, self.window, self.seed = gamma, kind, window, seed

    def fit(self, X, y, rel=None):
        rel = relevance(X, y) if rel is None else rel
        self.s_ = rel ** self.gamma
        Z = np.ascontiguousarray(X * self.s_, dtype=np.float64)
        # rescale so that the typical squared distance does not depend on gamma
        self.scale_ = 1 / np.sqrt((self.s_ ** 2).sum())
        Z = Z * self.scale_
        k = int(self.n_proto)
        P = [MiniBatchKMeans(k, batch_size=2048, n_init=1, max_iter=20, random_state=self.seed)
             .fit(Z[y == c]).cluster_centers_ for c in range(N_CLASSES)]
        self.P_ = np.ascontiguousarray(np.vstack(P), dtype=np.float64)
        self.c_ = np.repeat(np.arange(N_CLASSES), k)
        r = np.random.RandomState(self.seed)
        order = np.concatenate([r.permutation(len(Z)) for _ in range(int(self.epochs))])
        _lvq_train(Z, y.astype(np.int64), self.P_, self.c_, order, self.lr,
                   LVQ_KINDS.index(self.kind), self.window)
        self.classes_ = np.arange(N_CLASSES)
        return self

    def predict_proba(self, X):
        D = sq_dists(X * self.s_ * self.scale_, self.P_)
        d = np.column_stack([D[:, self.c_ == c].min(1) for c in range(N_CLASSES)])
        inv = 1 / (d + 1e-9)
        return inv / inv.sum(1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


class ANFIS(BaseEstimator, ClassifierMixin):
    """First-order Takagi-Sugeno ANFIS with Jang's hybrid learning.

    Scatter-partitioned rules are initialised by fuzzy c-means on the most relevant
    inputs. Each epoch solves the consequents by least squares (forward pass) and
    updates the Gaussian premise parameters by gradient descent (backward pass).
    """

    def __init__(self, n_inputs=5, n_rules=12, epochs=60, lr=0.03, alpha=1e-5, max_rows=20_000, seed=RS):
        self.n_inputs, self.n_rules, self.epochs, self.lr = n_inputs, n_rules, epochs, lr
        self.alpha, self.max_rows, self.seed = alpha, max_rows, seed

    def _design(self, Z):
        e = -0.5 * (((Z[:, None, :] - self.c_) / (self.logs_.exp() + 1e-3)) ** 2).sum(-1)
        w = torch.softmax(e, 1)                                   # normalised firing strengths
        Z1 = torch.cat([Z, torch.ones(len(Z), 1, dtype=Z.dtype)], 1)
        return (w[:, :, None] * Z1[:, None, :]).reshape(len(Z), -1)

    def _solve(self, H, T):
        A = H.T @ H + (self.alpha * len(H)) * torch.eye(H.shape[1], dtype=H.dtype)
        return torch.linalg.solve(A, H.T @ T)

    def fit(self, X, y, rel=None):
        torch.manual_seed(self.seed)
        rel = relevance(X, y) if rel is None else rel
        self.cols_ = np.argsort(-rel)[:self.n_inputs]
        r = np.random.RandomState(self.seed)
        Zall = torch.tensor(X[:, self.cols_], dtype=torch.float64)
        Tall = torch.eye(N_CLASSES, dtype=torch.float64)[torch.tensor(y)]
        i = r.choice(len(X), min(self.max_rows, len(X)), replace=False)
        Z, T = Zall[i], Tall[i]
        V, _, _ = fuzzy_cmeans(Z[:5000].numpy(), self.n_rules, m=1.5, max_iter=60, seed=self.seed)
        self.c_ = torch.tensor(V, dtype=torch.float64, requires_grad=True)
        self.logs_ = torch.zeros_like(self.c_).requires_grad_(True)
        opt = torch.optim.Adam([self.c_, self.logs_], lr=self.lr)
        self.loss_curve_ = []
        for _ in range(self.epochs):
            with torch.no_grad():
                self.W_ = self._solve(self._design(Z), T)
            loss = ((self._design(Z) @ self.W_ - T) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.loss_curve_.append(loss.item())
        with torch.no_grad():                                     # final consequents on all rows
            A = B = 0
            for k in range(0, len(Zall), 10_000):
                H = self._design(Zall[k:k + 10_000])
                A, B = A + H.T @ H, B + H.T @ Tall[k:k + 10_000]
            self.W_ = torch.linalg.solve(A + self.alpha * len(Zall) * torch.eye(len(A), dtype=A.dtype), B)
        self.classes_ = np.arange(N_CLASSES)
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            Z = torch.tensor(X[:, self.cols_], dtype=torch.float64)
            return _normalise(torch.cat([self._design(Z[k:k + 10_000]) @ self.W_
                                         for k in range(0, len(Z), 10_000)]).numpy())

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


class Elman(BaseEstimator, ClassifierMixin):
    """Feedback (recurrent) network: the hidden state is fed back through context units.

    The input is a [rows, weeks, features] tensor holding the covariates of the last
    `weeks` weeks of the same store and department. No past sales are used.
    """

    def __init__(self, hidden=64, epochs=15, lr=2e-3, batch=512, seed=RS):
        self.hidden, self.epochs, self.lr, self.batch, self.seed = hidden, epochs, lr, batch, seed

    def _forward(self, S):
        _, h = self.rnn_(S)
        return self.out_(h[-1])

    def fit(self, S, y):
        torch.manual_seed(self.seed)
        self.rnn_ = torch.nn.RNN(S.shape[2], self.hidden, batch_first=True)
        self.out_ = torch.nn.Linear(self.hidden, N_CLASSES)
        par = list(self.rnn_.parameters()) + list(self.out_.parameters())
        opt = torch.optim.Adam(par, lr=self.lr)
        S, t = torch.tensor(S), torch.tensor(y, dtype=torch.long)
        self.loss_curve_ = []
        for _ in range(self.epochs):
            perm, tot = torch.randperm(len(S)), 0.0
            for k in range(0, len(S), self.batch):
                b = perm[k:k + self.batch]
                loss = torch.nn.functional.cross_entropy(self._forward(S[b]), t[b])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(par, 1.0)
                opt.step()
                tot += loss.item() * len(b)
            self.loss_curve_.append(tot / len(S))
        return self

    def predict_proba(self, S):
        with torch.no_grad():
            return torch.cat([torch.softmax(self._forward(torch.tensor(S[k:k + 5000])), 1)
                              for k in range(0, len(S), 5000)]).numpy().astype(np.float64)


class SequenceBuilder:
    """Adds the covariates of the previous weeks of the same store to every row."""

    def __init__(self, df, weeks=4):
        self.weeks = weeks
        t = df.drop_duplicates(["Store", "Date"]).sort_values(["Store", "Date"])
        self.dates = np.sort(t["Date"].unique())
        self.stores = np.sort(t["Store"].unique())
        full = pd.MultiIndex.from_product([self.stores, self.dates])
        tab = t.set_index(["Store", "Date"])[WEEKLY].astype(float).reindex(full)
        tab = tab.groupby(level=0).ffill().groupby(level=0).bfill()
        self.tab = tab.values.reshape(len(self.stores), len(self.dates), -1)

    def __call__(self, meta, F, columns, mean, std):
        """meta: Store/Date of the rows; F: their standardised feature matrix."""
        si = np.searchsorted(self.stores, meta["Store"].values)
        di = np.searchsorted(self.dates, meta["Date"].values)
        pos = [columns.index(c) for c in WEEKLY]
        S = np.repeat(F[:, None, :], self.weeks, 1)
        for lag in range(1, self.weeks):
            S[:, self.weeks - 1 - lag, pos] = ((self.tab[si, np.maximum(di - lag, 0)] - mean[pos]) / std[pos])
        return S.astype(np.float32)


class PairMajority:
    """Non-learning reference: the most frequent training class of the Store x Dept pair."""

    def fit(self, X, y):
        d = pd.DataFrame({"s": X["Store"].astype(int).values, "d": X["Dept"].astype(int).values})
        c = pd.get_dummies(pd.Series(y)).astype(float)
        self.t_ = c.groupby([d["s"], d["d"]]).mean()
        return self

    def predict_proba(self, X):
        ix = pd.MultiIndex.from_arrays([X["Store"].astype(int), X["Dept"].astype(int)])
        return np.nan_to_num(self.t_.reindex(ix).values, nan=1 / N_CLASSES)


# ----------------------------------------------------------------- search spaces
def _log(u, a, b):
    return float(a * (b / a) ** u)


def decode_rbf(u):
    return dict(n_centers=int(round(_log(u[0], 10, 400))), width=_log(u[1], 0.3, 6.0),
                alpha=_log(u[2], 1e-9, 1e-2), gamma=float(1.5 * u[3]))


def decode_lvq(u):
    return dict(n_proto=int(round(_log(u[0], 1, 100))), lr=_log(u[1], 1e-3, 0.5),
                epochs=int(round(_log(u[2], 2, 30))), gamma=float(1.5 * u[3]),
                kind=LVQ_KINDS[min(int(u[4] * 3), 2)])


SPACES = {"RBF": (RBFNet, decode_rbf, 4, lambda p: p["n_centers"] / 400),
          "LVQ": (LVQ, decode_lvq, 5, lambda p: p["n_proto"] / 100)}
SIZE_PENALTY = 0.01


def make_objective(model, Xf, yf, Xv, yv, rel, log):
    """Validation macro-F1 minus a small penalty on network size (to be maximised)."""
    cls, decode, _, size = SPACES[model]

    def f(u):
        p = decode(np.clip(u, 0, 1))
        pred = cls(**p).fit(Xf, yf, rel=rel).predict(Xv)
        f1 = f1_score(yv, pred, average="macro")
        fit = f1 - SIZE_PENALTY * size(p)
        log.append({**p, "F1": f1, "fitness": fit})
        return fit
    return f


# ----------------------------------------------------------------- metaheuristics
# Every algorithm maximises f on [0,1]^d with exactly pop * gens evaluations.
def random_search(f, d, pop, gens, r):
    for _ in range(pop * gens):
        f(r.rand(d))


def ga(f, d, pop, gens, r):
    """Real-coded GA: tournament selection, blend crossover, Gaussian mutation, elitism of one."""
    X = r.rand(pop, d)
    F = np.array([f(x) for x in X])
    for g in range(1, gens):
        def pick():
            t = r.choice(pop, 3, replace=False)
            return X[t[F[t].argmax()]]
        kids = []
        for _ in range(pop):
            a, b = pick(), pick()
            w = r.uniform(-0.25, 1.25, d)
            c = np.where(r.rand() < 0.9, w * a + (1 - w) * b, a)
            c = c + (r.rand(d) < 1 / d) * r.normal(0, 0.15, d)
            kids.append(np.clip(c, 0, 1))
        K = np.array(kids)
        FK = np.array([f(x) for x in K])
        e, w = F.argmax(), FK.argmin()
        if F[e] > FK[w]:
            K[w], FK[w] = X[e], F[e]
        X, F = K, FK


def pso(f, d, pop, gens, r):
    X, V = r.rand(pop, d), np.zeros((pop, d))
    F = np.array([f(x) for x in X])
    P, FP = X.copy(), F.copy()
    for g in range(1, gens):
        w = 0.9 - 0.5 * g / gens
        G = P[FP.argmax()]
        V = np.clip(w * V + 1.5 * r.rand(pop, d) * (P - X) + 1.5 * r.rand(pop, d) * (G - X), -0.3, 0.3)
        X = np.clip(X + V, 0, 1)
        F = np.array([f(x) for x in X])
        b = F > FP
        P[b], FP[b] = X[b], F[b]


def de(f, d, pop, gens, r):
    """DE/rand/1/bin with F = 0.6 and CR = 0.9."""
    X = r.rand(pop, d)
    F = np.array([f(x) for x in X])
    for g in range(1, gens):
        for i in range(pop):
            a, b, c = r.choice([k for k in range(pop) if k != i], 3, replace=False)
            m = np.clip(X[a] + 0.6 * (X[b] - X[c]), 0, 1)
            cr = r.rand(d) < 0.9
            cr[r.randint(d)] = True
            u = np.where(cr, m, X[i])
            fu = f(u)
            if fu >= F[i]:
                X[i], F[i] = u, fu


def _leader_step(X, L, a, r):
    """Grey-wolf move: mean of the three positions proposed by alpha, beta and delta."""
    out = np.zeros_like(X)
    for lead in L:
        A, C = 2 * a * r.rand(*X.shape) - a, 2 * r.rand(*X.shape)
        out += lead - A * np.abs(C * lead - X)
    return out / 3


def gwo(f, d, pop, gens, r):
    X = r.rand(pop, d)
    F = np.array([f(x) for x in X])
    L, FL = X[np.argsort(-F)[:3]].copy(), np.sort(F)[::-1][:3].copy()
    for g in range(1, gens):
        X = np.clip(_leader_step(X, L, 2 * (1 - g / gens), r), 0, 1)
        F = np.array([f(x) for x in X])
        Z, FZ = np.vstack([L, X]), np.concatenate([FL, F])
        o = np.argsort(-FZ)[:3]
        L, FL = Z[o].copy(), FZ[o].copy()


def hpsogwo(f, d, pop, gens, r):
    """Hybrid PSO-GWO: the PSO social term is replaced by the grey-wolf leader position."""
    X, V = r.rand(pop, d), np.zeros((pop, d))
    F = np.array([f(x) for x in X])
    P, FP = X.copy(), F.copy()
    for g in range(1, gens):
        t = g / gens
        L = P[np.argsort(-FP)[:3]]
        target = np.clip(_leader_step(X, L, 2 * (1 - t), r), 0, 1)
        V = np.clip((0.7 - 0.4 * t) * V + 1.0 * r.rand(pop, d) * (P - X)
                    + 1.5 * r.rand(pop, d) * (target - X), -0.3, 0.3)
        X = np.clip(X + V, 0, 1)
        F = np.array([f(x) for x in X])
        b = F > FP
        P[b], FP[b] = X[b], F[b]


ALGOS = {"Random": random_search, "GA": ga, "PSO": pso, "DE": de, "GWO": gwo, "PSO-GWO": hpsogwo}


def run_search(model, algo, seed, data, pop, gens):
    """One independent run; returns the log of every evaluated configuration."""
    from threadpoolctl import threadpool_limits
    log, t = [], time.time()
    with threadpool_limits(1):
        f = make_objective(model, *data, log)
        ALGOS[algo](f, SPACES[model][2], pop, gens, np.random.RandomState(seed))
    out = pd.DataFrame(log)
    out["model"], out["algo"], out["seed"], out["eval"] = model, algo, seed, np.arange(1, len(out) + 1)
    out["run_time"] = time.time() - t
    return out
