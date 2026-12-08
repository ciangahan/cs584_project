import numpy as np, gensim.downloader as api

with open("clean_data/twfsentiment/vocab_ext.txt", encoding="utf-8") as f:
    vocab = f.read().split("\n")

wv = api.load("glove-twitter-200")
mat = np.zeros((len(vocab), wv.vector_size), dtype="float32")
for i, w in enumerate(vocab):
    if w in wv:
        mat[i] = wv[w]

np.save("clean_data/twfsentiment/embedding_matrix_extended.npy", mat)


# # build extended embedding matrix
# VOCAB_OLD = os.path.join("../clean_data", "twfsentiment", "vocab_verified.txt")
# VOCAB_EXT = os.path.join("../clean_data", "twfsentiment", "vocab_ext.txt")

# with open(VOCAB_OLD, encoding="utf-8") as f:
#     vocab_old = f.read().split("\n")
#     n_old = len(vocab_old)
# with open(VOCAB_EXT, encoding="utf-8") as f:
#     vocab_ext = f.read().split("\n")
#     n_ext = len(vocab_ext)


# wv = api.load("glove-twitter-200")
# ext = np.zeros((n_ext, 200), dtype="float32")
# for i in range(n_old, n_ext):
#     w = vocab_ext[i]

#     # optional override of cashtags with the truncated text
#     # key = w[len("cashtag_"):] if w.startswith("cashtag_") else w
#     if w in wv:
#         ext[i] = wv[w]
#     # elif key in wv: 
#     #     ext[i] = wv[key]
#     # else:
#     #     ext[i] = rng.normal(0, old_tok.std(), 200)
# ext[:n_old] = old_tok