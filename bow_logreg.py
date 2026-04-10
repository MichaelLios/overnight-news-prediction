"""
Bag-of-words + logistic regression to predict open-to-close price direction
on days with overnight syndicate news.

Overnight news definition (all timestamps are NYC time):
  - Before 09:30  → same calendar day's trading session
  - 16:00 or later → next calendar day's trading session (i.e., next open)
  - 09:30–15:59   → EXCLUDED (during trading hours; too late to trade on the open)
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, roc_auc_score,
    accuracy_score, precision_score, recall_score, f1_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline

DATA_DIR = '/Users/michaellios/Desktop/syndicate-data'

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
print("Loading offerings...")
offerings = pd.concat(
    [pd.read_csv(f'{DATA_DIR}/temp_offerings_{yr}_anon.tsv', sep='\t')
     for yr in [2021, 2022, 2023, 2024]],
    ignore_index=True,
)
offerings['timestamp'] = pd.to_datetime(offerings['timestamp'])

print("Loading prices...")
prices = pd.read_csv(f'{DATA_DIR}/temp_prices_2021_2024_anon.tsv', sep='\t',
                     parse_dates=['date'])

print(f"  Offerings rows: {len(offerings):,}")
print(f"  Prices rows:    {len(prices):,}")

# ---------------------------------------------------------------------------
# 2. Overnight filter — assign each article to the trading date it informs
# ---------------------------------------------------------------------------
def overnight_trading_date(ts):
    """
    Return the trading date that an article at timestamp `ts` (NYC) informs.
    Returns None if the article arrived during the trading session.
    """
    h, m = ts.hour, ts.minute
    if h < 9 or (h == 9 and m < 30):          # 00:00 – 09:29 pre-market
        return ts.normalize()                  # same calendar day
    elif h >= 16:                              # 16:00+ post-market
        return ts.normalize() + pd.Timedelta(days=1)
    else:                                      # 09:30 – 15:59 during market
        return pd.NaT

offerings['trading_date'] = offerings['timestamp'].apply(overnight_trading_date)
overnight = offerings[offerings['trading_date'].notna()].copy()

n_excluded = len(offerings) - len(overnight)
print(f"\nNews articles excluded (during trading hours): {n_excluded:,}")
print(f"Overnight articles kept: {len(overnight):,}")

# Show distribution of news timing
overnight['hour'] = overnight['timestamp'].dt.hour
print("\nOvernight article timing distribution (hour):")
print(overnight['hour'].value_counts().sort_index().to_string())

# ---------------------------------------------------------------------------
# 3. Aggregate multiple articles per (symbol, date) into one text blob
# ---------------------------------------------------------------------------
overnight['text'] = (overnight['headline'].fillna('') + ' '
                     + overnight['body'].fillna('')).str.strip()

news_agg = (
    overnight
    .groupby(['symbol', 'trading_date'])['text']
    .apply(' '.join)
    .reset_index()
)

# ---------------------------------------------------------------------------
# 4. Join to prices and compute open-to-close return
# ---------------------------------------------------------------------------
prices_lu = prices.set_index(['symbol', 'date'])[['open', 'close']]

def get_return(row):
    key = (row['symbol'], row['trading_date'])
    try:
        p = prices_lu.loc[key]
        if p['open'] > 0:
            return (p['close'] - p['open']) / p['open']
    except KeyError:
        pass
    return np.nan

news_agg['return'] = news_agg.apply(get_return, axis=1)
news_agg.dropna(subset=['return'], inplace=True)

print(f"\nSamples with matched price data: {len(news_agg):,}")
print(f"Return stats:\n{news_agg['return'].describe().round(4).to_string()}")

# Binary label: 1 = close > open, 0 = close <= open
news_agg['label'] = (news_agg['return'] > 0).astype(int)
vc = news_agg['label'].value_counts()
print(f"\nLabel distribution:  UP={vc.get(1,0)}  DOWN/FLAT={vc.get(0,0)}")

# ---------------------------------------------------------------------------
# 5. Build pipeline and evaluate with time-series cross-validation
# ---------------------------------------------------------------------------
news_agg.sort_values('trading_date', inplace=True)
news_agg.reset_index(drop=True, inplace=True)

X = news_agg['text']
y = news_agg['label']

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=10_000,
        ngram_range=(1, 2),
        sublinear_tf=True,        # log(1 + tf)
        stop_words='english',
        min_df=3,
        strip_accents='unicode',
    )),
    ('clf', LogisticRegression(
        C=0.5,
        max_iter=2000,
        class_weight='balanced',
        solver='lbfgs',
        random_state=42,
    )),
])

print("\n--- Time-series 5-fold cross-validation ---")
tscv = TimeSeriesSplit(n_splits=5)

for metric, name in [('roc_auc', 'ROC-AUC'), ('accuracy', 'Accuracy')]:
    scores = cross_val_score(pipeline, X, y, cv=tscv, scoring=metric)
    print(f"{name}: {scores.round(4)}  mean={scores.mean():.4f}  std={scores.std():.4f}")

# ---------------------------------------------------------------------------
# 6. Fit on full dataset and inspect top features
# ---------------------------------------------------------------------------
print("\n--- Fitting on full dataset ---")
pipeline.fit(X, y)

vocab  = pipeline.named_steps['tfidf'].get_feature_names_out()
coef   = pipeline.named_steps['clf'].coef_[0]
top_n  = 25

top_pos_idx = np.argsort(coef)[-top_n:][::-1]
top_neg_idx = np.argsort(coef)[:top_n]

print(f"\nTop {top_n} tokens associated with UP open-to-close:")
for i in top_pos_idx:
    print(f"  {vocab[i]:<40s}  coef={coef[i]:+.4f}")

print(f"\nTop {top_n} tokens associated with DOWN open-to-close:")
for i in top_neg_idx:
    print(f"  {vocab[i]:<40s}  coef={coef[i]:+.4f}")

# ---------------------------------------------------------------------------
# 7. Final evaluation on the last chronological fold (out-of-sample)
# ---------------------------------------------------------------------------
splits = list(tscv.split(X))
train_idx, test_idx = splits[-1]
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

pipeline.fit(X_train, y_train)
y_pred  = pipeline.predict(X_test)
y_prob  = pipeline.predict_proba(X_test)[:, 1]

print("\n--- Out-of-sample (last fold) evaluation ---")
print(f"Period: {news_agg.iloc[test_idx[0]]['trading_date'].date()} "
      f"→ {news_agg.iloc[test_idx[-1]]['trading_date'].date()}")
print(classification_report(y_test, y_pred, target_names=['DOWN/FLAT', 'UP']))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

# ---------------------------------------------------------------------------
# 8. Baseline comparison
# ---------------------------------------------------------------------------
print("\n--- Baseline comparison ---")

test_df = news_agg.iloc[test_idx].copy()
test_df['prob_up']   = y_prob
test_df['predicted'] = y_pred
test_df_sorted = test_df.sort_values('trading_date')

actual_returns   = test_df_sorted['return'].values
y_true           = test_df_sorted['label'].values
pred_model       = test_df_sorted['predicted'].values
prob_model       = test_df_sorted['prob_up'].values

# Always DOWN
pred_always_down = np.zeros(len(y_true), dtype=int)
prob_always_down = np.zeros(len(y_true))

# Keyword rule: 'registered direct' or 'warrant' → DOWN (0), else UP (1)
kw_hit       = test_df_sorted['text'].str.contains(r'registered direct|warrant', case=False, regex=True)
pred_keyword = (~kw_hit).astype(int).values
prob_keyword = pred_keyword.astype(float)

def metrics(name, y_true, y_pred, y_prob):
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_prob)) > 1 else 0.5
    return {
        'Model':            name,
        'Accuracy':         round(accuracy_score(y_true, y_pred), 3),
        'ROC-AUC':          round(auc, 3),
        'Precision (DOWN)': round(precision_score(y_true, y_pred, pos_label=0, zero_division=0), 3),
        'Recall (DOWN)':    round(recall_score(y_true, y_pred, pos_label=0, zero_division=0), 3),
        'F1 (DOWN)':        round(f1_score(y_true, y_pred, pos_label=0, zero_division=0), 3),
    }

results = pd.DataFrame([
    metrics('Always DOWN',  y_true, pred_always_down, prob_always_down),
    metrics('Keyword rule', y_true, pred_keyword,     prob_keyword),
    metrics('BoW + LogReg', y_true, pred_model,       prob_model),
]).set_index('Model')
print(results.to_string())

def cum_pnl_summary(name, preds, returns):
    trade_rets = np.where(preds == 0, -returns, returns)
    print(f"  {name:<16s}  total={trade_rets.sum():+.3f}  "
          f"win_rate={np.mean(trade_rets>0):.1%}  avg_trade={trade_rets.mean():+.4f}")

print("\nP&L summary (short DOWN, long UP, no costs):")
cum_pnl_summary('BoW + LogReg',  pred_model,       actual_returns)
cum_pnl_summary('Always SHORT',  pred_always_down, actual_returns)
cum_pnl_summary('Keyword rule',  pred_keyword,     actual_returns)
