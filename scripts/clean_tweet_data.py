import numpy as np
import pandas as pd
import yfinance as yf

BUFFER_DAYS = 50
VOL_WINDOW = 30
MARKET_CLOSE_HOUR = 16

train = pd.read_csv("./data/twfhydrated/tweetfinsent_train_raw.csv")
test = pd.read_csv("./data/twfhydrated/tweetfinsent_test_raw.csv")

train_l = len(train)
test_l = len(test)

train = train.dropna()
test = test.dropna()

print(f"Discarding {train_l - len(train)} of {train_l} empty train tweets and {test_l - len(test)} of {test_l} empty test tweets")

# Parse timestamps (UTC) and convert to US/Eastern for trading-day assignment
for df in (train, test):
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)

all_tweets = pd.concat([train, test])
tickers = all_tweets["Target_Ticker"].str.lstrip("$").unique().tolist()

start = all_tweets.created_at.min().date() - pd.Timedelta(days=BUFFER_DAYS)
end = all_tweets.created_at.max().date() + pd.Timedelta(days=7)

px = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
px.index = pd.to_datetime(px.index).tz_localize(None)

missing = [t for t in tickers if t not in px.columns or px[t].isna().all()]
if missing:
    print(f"No price data returned for: {missing}")

daily_ret = px.pct_change()
feat_wide = {
    # return realized on the tweet's trading day: close[t] / close[t-1] - 1
    "ret_1d": daily_ret,
    # return over the tweet day and the next day: close[t+1] / close[t-1] - 1
    "ret_2d": px.pct_change(2).shift(-1),
    # std of daily returns over the VOL_WINDOW trading days ending the day before t
    "vol_30d": daily_ret.rolling(VOL_WINDOW).std().shift(1),
}


def add_features(df):
    df = df.copy()
    df["ticker"] = df["Target_Ticker"].str.lstrip("$")

    # Assign each tweet to a trading day (post-close is assigned to the next day)
    local = df["created_at"].dt.tz_convert("America/New_York")
    eff_date = local.dt.tz_localize(None).dt.normalize()
    eff_date = eff_date + pd.to_timedelta((local.dt.hour >= MARKET_CLOSE_HOUR).astype(int), unit="D")

    pos = px.index.searchsorted(eff_date.to_numpy(), side="left")
    in_range = pos < len(px.index)
    pos = np.where(in_range, pos, 0)
    df["trade_date"] = px.index[pos].where(in_range)

    col_idx = px.columns.get_indexer(df["ticker"])
    valid = in_range & (col_idx >= 0)

    for name, wide in feat_wide.items():
        vals = wide.to_numpy()[pos, np.where(col_idx >= 0, col_idx, 0)]
        df[name] = np.where(valid, vals, np.nan)

    return df.drop(columns=["ticker"])

train_l_2 = len(train)
test_l_2 = len(test)

train = add_features(train).dropna()
test = add_features(test).dropna()

print(f"Discarding {train_l_2 - len(train)} of {train_l_2} empty train price data and {test_l_2 - len(test)} of {test_l_2} empty test price data")

print(train.head())
print(test.head())

train.to_csv("data/twfhydrated/tweetfinsent_train_clean.csv")
test.to_csv("data/twfhydrated/tweetfinsent_test_clean.csv")
