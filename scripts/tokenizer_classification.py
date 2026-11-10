import pandas as pd
import tensorflow as tf
import os
import numpy as np
import gensim.downloader as api

#clean the tweet by replacing urls, mentions, cashtags, etc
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

#load the raw data
train_df = pd.read_csv("data/twfclassification/train_data.csv") 
valid_df = pd.read_csv("data/twfclassification/valid_data.csv") 
test_df = pd.read_csv("data/twfclassification/test_data.csv")

train_text = train_df["text"].astype(str).values
valid_text = valid_df["text"].astype(str).values
test_text = test_df["text"].astype(str).values
train_labels = train_df["label"].values
valid_labels = valid_df["label"].values
test_labels = test_df["label"].values

#uses a TextVectorization layer to both clean and tokenize the data
vectorize_layer = tf.keras.layers.TextVectorization(
    max_tokens=30000,
    standardize=clean_text,
    split='whitespace',
    output_mode='int',
    output_sequence_length=64,
)

#builds the vocabulary from the training set
train_text_ds = tf.data.Dataset.from_tensor_slices(train_text)
vectorize_layer.adapt(train_text_ds)

#convert splits to integer token arrays
train_sequences_ds = tf.data.Dataset.from_tensor_slices(train_text).batch(1024)
train_sequences = np.concatenate([vectorize_layer(b).numpy() for b in train_sequences_ds], axis=0).astype(np.int32)

valid_sequences_ds = tf.data.Dataset.from_tensor_slices(valid_text).batch(1024)
valid_sequences = np.concatenate([vectorize_layer(b).numpy() for b in valid_sequences_ds], axis=0).astype(np.int32)

test_sequences_ds = tf.data.Dataset.from_tensor_slices(test_text).batch(1024)
test_sequences = np.concatenate([vectorize_layer(b).numpy() for b in test_sequences_ds], axis=0).astype(np.int32)

OUTPUT_DIR = os.path.join("clean_data", "twfclassification")

os.makedirs(OUTPUT_DIR, exist_ok=True)

#save cleaned data as csv
pd.DataFrame({
    "tokens": [" ".join(map(str, row)) for row in train_sequences],
    "label":  train_labels,
}).to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False, quoting=1)

pd.DataFrame({
    "tokens": [" ".join(map(str, row)) for row in valid_sequences],
    "label":  valid_labels,
}).to_csv(os.path.join(OUTPUT_DIR, "valid.csv"), index=False, quoting=1)

pd.DataFrame({
    "tokens": [" ".join(map(str, row)) for row in test_sequences],
    "label":  test_labels,
}).to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False, quoting=1)

#Load the twitter embedding model
def load_embedding_model():
  wv_from_bin = api.load("glove-twitter-200")
  print("Loaded vocab size %i" % len(list(wv_from_bin.index_to_key)))
  return wv_from_bin
# -----------------------------------
# Run Cell to Load Word Vectors
# Note: This will take a couple minutes
# -----------------------------------
wv_from_bin = load_embedding_model()

embedding_dim = wv_from_bin.vector_size

vocab = vectorize_layer.get_vocabulary()
vocab_size = len(vocab)

#create embedding matrix for this vocabulary
embedding_matrix = np.zeros((vocab_size, embedding_dim), dtype="float32")

for i, word in enumerate(vocab):
    if word in wv_from_bin:
        embedding_matrix[i] = wv_from_bin[word]

#save the matrix alongside the cleaned data
np.save(os.path.join(OUTPUT_DIR, "embedding_matrix.npy"), embedding_matrix)