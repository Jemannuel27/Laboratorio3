import numpy as np

def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)

def cross_attention(encoder_out, decoder_state):
    """
    Implementa o Scaled Dot-Product Cross-Attention.
    """

    d_model = encoder_out.shape[-1]
    d_k = 64  # dimensão reduzida

    # Matrizes de projeção
    Wq = np.random.randn(d_model, d_k)
    Wk = np.random.randn(d_model, d_k)
    Wv = np.random.randn(d_model, d_k)

    Q = decoder_state @ Wq     # (1, seq_dec, d_k)
    K = encoder_out @ Wk       # (1, seq_enc, d_k)
    V = encoder_out @ Wv       # (1, seq_enc, d_k)

    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_k)
    att = softmax(scores)
    out = att @ V

    return out, att, scores

def testar_cross_attention():
    print("\n=== TAREFA 2 — CROSS ATTENTION ===\n")

    encoder_out = np.random.randn(1, 10, 512)
    decoder_state = np.random.randn(1, 4, 512)

    out, att, scores = cross_attention(encoder_out, decoder_state)

    print("Scores (QKᵀ / sqrt(dk)):\n", scores)
    print("\nSoftmax dos scores:\n", att)
    print("\nSaída final (Atenção × V):\n", out)