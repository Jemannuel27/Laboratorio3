import numpy as np

def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)

def create_causal_mask(seq_len):
    """
    Cria uma máscara triangular superior com -inf para bloquear posições futuras.
    """
    mask = np.triu(np.ones((seq_len, seq_len)) * -np.inf, k=1)
    return mask

def testar_mascara():
    seq_len = 4

    # QK^T artificial
    scores = np.random.randn(seq_len, seq_len)

    print("=== TAREFA 1 — MÁSCARA CAUSAL ===\n")
    print("QK^T ANTES da máscara:\n", scores)

    mask = create_causal_mask(seq_len)
    print("\nMáscara causal:\n", mask)

    masked_scores = scores + mask
    print("\nQK^T DEPOIS da máscara:\n", masked_scores)

    probs = softmax(masked_scores)
    print("\nSoftmax aplicado:\n", probs)