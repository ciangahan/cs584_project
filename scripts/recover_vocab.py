import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf

# recover vocabulary to tokenize new test set without corrupting embeddings from existing transformer model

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


ORIG_DIR = os.path.join("data", "twfsentiment")          # raw text CSVs (column: text)
SAVED_DIR = os.path.join("clean_data", "twfsentiment")   # saved token CSVs (column: tokens)
OUT_PATH = os.path.join(SAVED_DIR, "vocab_verified.txt")
MATRIX_PATH = os.path.join(SAVED_DIR, "embedding_matrix.npy")
SPLITS = ["train", "valid", "test"]


def tokenize(layer, texts):
    ds = tf.data.Dataset.from_tensor_slices(texts).batch(1024)
    return np.concatenate([layer(b).numpy() for b in ds], axis=0).astype(np.int32)


def load_saved_tokens(path):
    col = pd.read_csv(path)["tokens"]
    return np.array([list(map(int, s.split())) for s in col], dtype=np.int32)


def main():
    if os.path.exists(OUT_PATH):
        sys.exit(f"{OUT_PATH} already exists; refusing to overwrite. Delete it manually if intended.")

    # rebuild vocabulary from the original TRAIN text only (same as the original run)
    raw = {s: pd.read_csv(os.path.join(ORIG_DIR, f"{s}.csv"))["text"].astype(str).values
           for s in SPLITS}
    layer = tf.keras.layers.TextVectorization(
        max_tokens=30000,
        standardize=clean_text,
        split="whitespace",
        output_mode="int",
        output_sequence_length=64,
    )
    layer.adapt(tf.data.Dataset.from_tensor_slices(raw["train"]))
    vocab = layer.get_vocabulary()
    print(f"Rebuilt vocabulary size: {len(vocab)}")

    # verify splits match saved tokenization
    ok = True
    for s in SPLITS:
        rebuilt = tokenize(layer, raw[s])
        saved = load_saved_tokens(os.path.join(SAVED_DIR, f"{s}.csv"))
        if rebuilt.shape != saved.shape:
            print(f"[{s}] FAIL: shape {rebuilt.shape} vs saved {saved.shape}")
            ok = False
            continue
        bad = np.where((rebuilt != saved).any(axis=1))[0]
        if len(bad) == 0:
            print(f"[{s}] OK: all {len(saved)} rows identical")
        else:
            ok = False
            print(f"[{s}] FAIL: {len(bad)} of {len(saved)} rows differ; first at row {bad[0]}")
            print(f"   text:    {raw[s][bad[0]]!r}")
            print(f"   rebuilt: {rebuilt[bad[0]][:20]}")
            print(f"   saved:   {saved[bad[0]][:20]}")

    # check embedding matrix size against the saved embedding matrix
    if os.path.exists(MATRIX_PATH):
        rows = np.load(MATRIX_PATH, mmap_mode="r").shape[0]
        if rows == len(vocab):
            print(f"[matrix] OK: {rows} rows match vocabulary size")
        else:
            ok = False
            print(f"[matrix] FAIL: {rows} rows vs vocabulary size {len(vocab)}")
    else:
        print(f"[matrix] skipped: {MATRIX_PATH} not found")

    if not ok:
        sys.exit("Verification failed; vocab NOT written. Do not reuse the old model's embeddings "
                 "with this vocabulary.")
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(vocab))
    print(f"Verified vocabulary written to {OUT_PATH}")


if __name__ == "__main__":
    main()