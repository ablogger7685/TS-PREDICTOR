# ts-predictor

10,000+ time points ka CSV do, aur ye agle N steps ka prediction aur probability dega.

## Use
```bash
pip install pandas numpy
python scripts/make_sample.py
python scripts/predict.py --csv sample_series.csv --horizon 5
```

Method: log-returns par ridge regression, direct multi-horizon prediction, time-ordered validation, naive zero-change baseline se comparison.

Ye guarantee nahi hai. Financial advice nahi hai.
