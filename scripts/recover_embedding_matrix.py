import numpy as np, gensim.downloader as api

with open("clean_data/twfsentiment/vocab_verified.txt", encoding="utf-8") as f:
    vocab = f.read().split("\n")

wv = api.load("glove-twitter-200")
mat = np.zeros((len(vocab), wv.vector_size), dtype="float32")
for i, w in enumerate(vocab):
    if w in wv:
        mat[i] = wv[w]

np.save("clean_data/twfsentiment/embedding_matrix_regen.npy", mat)