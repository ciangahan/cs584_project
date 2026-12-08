import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf

# tokenize new sentiment dataset based on existing sentiment vocab

VOCAB_PATH = os.path.join("clean_data", "twfsentiment", "vocab_ext.txt")
MATRIX_PATH = os.path.join("clean_data", "twfsentiment", "embedding_matrix_extended.npy")
IN_DIR = os.path.join("data", "twfhydrated")
OUT_DIR = os.path.join("clean_data", "twfhydrated")

INPUTS = {
    "train_senttok_ext": os.path.join(IN_DIR, "tweetfinsent_train_clean.csv"),
    "test_senttok_ext": os.path.join(IN_DIR, "tweetfinsent_test_clean.csv"),
}

LABEL_MAP = {"NEGATIVE": 0, "POSITIVE": 1, "NEUTRAL": 2}

# metadata carried through so tokens can be joined back to prices/returns
KEEP_COLS = ["Tweet_ID", "Target_Ticker", "Sentiment", "created_at",
             "trade_date", "ret_1d", "ret_2d", "vol_30d"]

UNK_ID = 1
PAD_ID = 0

def clean_text(text):
    text = tf.strings.lower(text)
    text = tf.strings.regex_replace(text, r'https?://\S+', ' urltoken ')
    text = tf.strings.regex_replace(text, r'@\w+', ' mentiontoken ')
    text = tf.strings.regex_replace(text, r'\$([A-Za-z]{1,5})\b', r' cashtag_\1 ')
    text = tf.strings.regex_replace(text, r'&amp;', ' and ')
    text = tf.strings.regex_replace(text, r'&gt;', ' gt ')
    text = tf.strings.regex_replace(text, r'&lt;', ' lt ')
    text = tf.strings.regex_replace(text, r'[^a-z0-9_\s]', ' ')
    return text


def load_layer():
    if not os.path.exists(VOCAB_PATH):
        sys.exit(f"Missing recovered vocabulary at {VOCAB_PATH}")
    with open(VOCAB_PATH, encoding="utf-8") as f:
        vocab = f.read().split("\n")
    layer = tf.keras.layers.TextVectorization(
        max_tokens=30000,
        standardize=clean_text,
        split="whitespace",
        output_mode="int",
        output_sequence_length=64,
        vocabulary=vocab[2:]
    ) # layer re-adds '' and '[UNK]'

    # safeguards: the layer's vocab must be exactly the saved one
    if layer.get_vocabulary() != vocab:
        sys.exit("Loaded layer vocabulary differs from vocab_verified.txt; aborting.")
    if os.path.exists(MATRIX_PATH):
        rows = np.load(MATRIX_PATH, mmap_mode="r").shape[0]
        if rows != len(vocab):
            sys.exit(f"Vocabulary size {len(vocab)} != embedding matrix rows {rows}; aborting.")
    print(f"Loaded frozen vocabulary: {len(vocab)} tokens")
    return layer


def tokenize(layer, texts):
    ds = tf.data.Dataset.from_tensor_slices(texts).batch(1024)
    return np.concatenate([layer(b).numpy() for b in ds], axis=0).astype(np.int32)


def main():
    layer = load_layer()
    os.makedirs(OUT_DIR, exist_ok=True)

    for name, path in INPUTS.items():
        df = pd.read_csv(path)
        n0 = len(df)
        df = df.dropna(subset=["text", "Sentiment"]).reset_index(drop=True)
        if len(df) < n0:
            print(f"[{name}] dropped {n0 - len(df)} rows with missing text/label")

        unmapped = set(df["Sentiment"].unique()) - set(LABEL_MAP)
        if unmapped:
            sys.exit(f"[{name}] labels not in LABEL_MAP: {unmapped}")

        seqs = tokenize(layer, df["text"].astype(str).values)

        non_pad = seqs != PAD_ID
        unk_rate = ((seqs == UNK_ID) & non_pad).sum() / max(non_pad.sum(), 1)
        empty = int((~non_pad.any(axis=1)).sum())
        print(f"[{name}] {len(df)} tweets | UNK rate {unk_rate:.1%} | "
              f"empty-after-cleaning {empty} | max length used {int(non_pad.sum(axis=1).max())}/{seqs.shape[1]}")

        out = pd.DataFrame({
            "tokens": [" ".join(map(str, row)) for row in seqs],
            "label": df["Sentiment"].map(LABEL_MAP).astype(int).values,
        })
        for c in KEEP_COLS:
            if c in df.columns:
                out[c] = df[c].values

        out_path = os.path.join(OUT_DIR, f"{name}.csv")
        out.to_csv(out_path, index=False, quoting=1)
        print(f"[{name}] saved -> {out_path}")


if __name__ == "__main__":
    main()