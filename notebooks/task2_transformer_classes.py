import tensorflow as tf
from tensorflow.keras import layers, ops


class TransformerBlock(layers.Layer):
    def __init__(self, embedding_dim, num_heads, ff_dim, ff_dropout, l2, **kwargs):
        super().__init__(**kwargs) # passing **kwargs makes it simpler to load a model using this from a .keras file
        regularizer = tf.keras.regularizers.L2(l2)
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embedding_dim)

        # Feed forward network sub-block
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation="relu", kernel_regularizer=regularizer),
            layers.Dense(embedding_dim, kernel_regularizer=regularizer),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(ff_dropout)
        self.dropout2 = layers.Dropout(ff_dropout)

    def call(self, inputs):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output)
        return self.layernorm2(out1 + ffn_output)


class TokenAndPositionEmbedding(layers.Layer):
    def __init__(self, maxlen, vocab_size, embedding_dim, **kwargs):
        super().__init__(**kwargs) # passing **kwargs makes it simpler to load a model using this from a .keras file
        self.token_emb = layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim)
        self.pos_emb = layers.Embedding(input_dim=maxlen, output_dim=embedding_dim)

    def call(self, x):
        maxlen = ops.shape(x)[-1]
        positions = ops.arange(start=0, stop=maxlen, step=1)
        positions = self.pos_emb(positions)
        x = self.token_emb(x)
        return x + positions
