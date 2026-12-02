#!/usr/bin/env python3
"""10,000 synthetic time points for testing."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 10000
r = rng.normal(0.0002, 0.01, n)
close = 100 * np.exp(np.cumsum(r))
dates = pd.date_range("2000-01-03", periods=n, freq="B")
pd.DataFrame({"date": dates, "close": close}).to_csv("sample_series.csv", index=False)
print("sample_series.csv created")
