import os
import sys
from collections import Counter

import pandas as pd
import tensorflow as tf

def clean_text(text):
    text = tf.strings.lower(text)
    text = tf.strings.regex_replace(text, r'https?://\S+', ' urltoken ')
    text = tf.strings.regex_replace(text, r'@\w+', ' mentiontoken ')
    text = tf.strings.regex_replace(text, r'\$([A-Za-z]{1,5})\b', r' cashtag_\1 ')
    text = tf.strings.regex_replace(text, r'&amp;', ' and ')
    text = tf.strings.regex_replace(text, r'&gt;',  ' gt ')
    text = tf.strings.regex_replace(text, r'&lt;',  ' lt ')
    text = tf.strings.regex_replace(text, r'[^a-z0-9_\s]', ' ')
    return text

VOCAB_IN = os.path.join("clean_data", "twfsentiment", "vocab_verified.txt")
VOCAB_OUT = os.path.join("clean_data", "twfsentiment", "vocab_ext.txt")
NEW_TRAIN = os.path.join("data", "twfhydrated", "tweetfinsent_train_clean.csv")

MIN_COUNT = 2


def main():
    if os.path.exists(VOCAB_OUT):
        sys.exit(f"{VOCAB_OUT} already exists; refusing to overwrite.")
    if not os.path.exists(VOCAB_IN):
        sys.exit(f"Missing {VOCAB_IN}; run recover_vocab.py first.")

    with open(VOCAB_IN, encoding="utf-8") as f:
        vocab = f.read().split("\n")
    known = set(vocab)
    assert vocab[0] == "" and vocab[1] == "[UNK]", "unexpected vocab header"

    texts = pd.read_csv(NEW_TRAIN)["text"].dropna().astype(str).values
    cleaned = []
    for i in range(0, len(texts), 1024):
        cleaned.extend(t.decode("utf-8") for t in clean_text(tf.constant(texts[i:i + 1024])).numpy())

    counts = Counter(tok for line in cleaned for tok in line.split())
    new = [(w, c) for w, c in counts.items() if w not in known and c >= MIN_COUNT]
    new.sort(key=lambda x: (-x[1], x[0]))  # most frequent first, alphabetical ties -> deterministic
    new_words = [w for w, _ in new]

    ext = vocab + new_words

    # ensure old mapping is preserved
    assert ext[:len(vocab)] == vocab, "existing ids changed!"
    assert len(set(ext)) == len(ext), "duplicate tokens in extended vocab"

    with open(VOCAB_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(ext))

    total_tokens = sum(counts.values())
    unk_before = sum(c for w, c in counts.items() if w not in known)
    covered_after = sum(c for w, c in counts.items() if w in known or w in set(new_words))
    print(f"Old vocab: {len(vocab)} | added: {len(new_words)} | new vocab: {len(ext)}")
    print(f"New-set token coverage: {1 - unk_before / total_tokens:.1%} -> {covered_after / total_tokens:.1%}")
    print(f"First added words: {new_words[:10]}")
    print(f"Saved to {VOCAB_OUT}. New ids start at {len(vocab)}.")


if __name__ == "__main__":
    main()