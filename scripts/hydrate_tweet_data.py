import numpy as np
import pandas as pd
import requests, time, os

from dotenv import load_dotenv

load_dotenv(".env")

# decode datetime from tweet id
def tweet_id_to_datetime(tweet_id):
    ms = (int(tweet_id) >> 22) + 1288834974657
    return pd.to_datetime(ms, unit="ms", utc=True)

for set in ["Train", "Test"]:
    url = f"https://raw.githubusercontent.com/jpmcair/tweetfinsent/main/TweetFinSent_{set}.json"
    df = pd.read_json(url)            # use lines=True if it's JSON Lines
    df["created_at"] = df["Tweet_ID"].map(tweet_id_to_datetime)

    headers = {"Authorization": f"Bearer {os.environ.get("X_BEARER_TOKEN")}"}
    texts = {}
    ids = df["Tweet_ID"].astype(str).unique().tolist()
    for i in range(0, len(ids), 100):
        r = requests.get("https://api.x.com/2/tweets",
                        headers=headers,
                        params={"ids": ",".join(ids[i:i+100]),
                                "tweet.fields": "created_at,text"})
        if r.status_code == 429:      # rate limited: wait and retry
            time.sleep(900); continue
        for t in r.json().get("data", []):
            texts[t["id"]] = t["text"]

    output_dir = "data/twfhydrated"
    os.makedirs(output_dir, exist_ok=True)

    df["text"] = df["Tweet_ID"].astype(str).map(texts)
    df.to_csv(f"data/twfhydrated/tweetfinsent_{set.lower()}_raw.csv", index=False)