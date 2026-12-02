#!/usr/bin/env python3
"""
ts-predictor: 10,000+ time points ko analyze karke agle N steps ka prediction deta hai.

Usage:
    python scripts/predict.py --csv data.csv [--col close] [--horizon 5] [--train-frac 0.7]

Method: log-returns par ridge regression (lag + rolling features), direct multi-horizon.
Validation: time-ordered split (train pehle, test baad mein). Model ko naive
"zero change" baseline se compare karta hai. Agar model baseline se behtar nahi
hai to output mein saaf likha jata hai.

IMPORTANT: Ye probability hai, guarantee nahi. Financial advice nahi hai.
"""
import argparse
import json
import math

import numpy as np
import pandas as pd

LAGS = 10
WIN_SHORT, WIN_LONG = 5, 20


def load(path, col=None):
    df = pd.read_csv(path)
    if col is None:
        lower = {c.lower(): c for c in df.columns}
        if "close" in lower:
            col = lower["close"]
        else:
            num = df.select_dtypes(include=[np.number]).columns
            if len(num) == 0:
                raise ValueError("Koi numeric column nahi mila")
            col = num[-1]
    if col not in df.columns:
        raise ValueError(f"Column '{col}' CSV mein nahi hai. Columns: {list(df.columns)}")
    s = pd.to_numeric(df[col], errors="coerce").dropna().reset_index(drop=True)
    s = s[s > 0]
    return s.to_numpy(dtype=float), col


def features(p):
    """Har time T ke liye features, sirf T se pehle ke data se (no lookahead)."""
    r = np.diff(np.log(p))  # r[k] = log(p[k+1]/p[k])
    n = len(p)
    rows, idx = [], []
    for T in range(WIN_LONG + 1, n):
        past = r[:T]
        f = list(past[-LAGS:][::-1]) + [
            past[-WIN_SHORT:].mean(), past[-WIN_SHORT:].std(),
            past[-WIN_LONG:].mean(), past[-WIN_LONG:].std(),
        ]
        rows.append(f)
        idx.append(T)
    return np.array(rows), np.array(idx)


def fit_ridge(X, y, lam=1.0):
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-12
    Z = (X - mu) / sd
    ym = y.mean()
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ (y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ w + ym


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--col", default=None, help="Price column (default: close ya last numeric)")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--lam", type=float, default=1.0)
    args = ap.parse_args()

    p, col = load(args.csv, args.col)
    n = len(p)
    if n < 500:
        raise SystemExit(f"Sirf {n} points hain. Kam se kam 500 chahiye, 10,000+ best hai.")

    X, idx = features(p)
    split_T = int(n * args.train_frac)
    results = {}
    for h in range(1, args.horizon + 1):
        ok = idx + h < n
        Xh, Ih = X[ok], idx[ok]
        y = np.log(p[Ih + h] / p[Ih])
        tr = (Ih + h) < split_T
        te = Ih >= split_T

        f_tr = fit_ridge(Xh[tr], y[tr], args.lam)
        pred = f_tr(Xh[te])
        yt = y[te]
        resid = yt - pred
        rmse_model = math.sqrt(np.mean(resid ** 2))
        rmse_zero = math.sqrt(np.mean(yt ** 2))
        skill = 1 - rmse_model / rmse_zero if rmse_zero > 0 else 0.0
        dir_acc = float(np.mean(np.sign(pred) == np.sign(yt)))
        sigma = float(resid.std())

        f_all = fit_ridge(Xh, y, args.lam)
        pn = float(f_all(X[-1:])[0])
        p_up = norm_cdf(pn / sigma) if sigma > 0 else float("nan")
        results[h] = {
            "predicted_price": round(float(p[-1] * math.exp(pn)), 4),
            "predicted_change_pct": round(float((math.exp(pn) - 1) * 100), 3),
            "prob_up": round(p_up, 4),
            "range_68pct": [round(float(p[-1] * math.exp(pn - sigma)), 4),
                            round(float(p[-1] * math.exp(pn + sigma)), 4)],
            "oos_directional_accuracy": round(dir_acc, 4),
            "oos_skill_vs_zero_forecast": round(float(skill), 4),
        }

    beats = [h for h, r in results.items() if r["oos_skill_vs_zero_forecast"] > 0.0]
    verdict = (
        f"Model zero-forecast baseline se behtar hai horizons {beats} par. Phir bhi probabilities approximate hain."
        if beats else
        "Model holdout data par naive baseline se behtar nahi hai. Ye series par koi reliable edge nahi mila; prediction par bharosa na karein."
    )

    report = {
        "data": {"points": int(n), "column": col, "last_value": float(p[-1])},
        "validation": {"train_points": int(split_T), "test_points": int(n - split_T), "method": "time-ordered split, ridge regression"},
        "predictions": results,
        "verdict": verdict,
        "disclaimer": "Historical pattern par based probability hai. Guarantee nahi. Financial advice nahi.",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
