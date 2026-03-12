import numpy as np

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def generate_next_token(current_sequence, encoder_out):
    """
    Gera o próximo token usando um vocabulário aleatório de 10.000 palavras.
    """
    vocab_size = 10000

    logits = np.random.randn(vocab_size)
    probs = softmax(logits)

    next_token = np.argmax(probs)
    return next_token

def loop_inferencia(encoder_out):
    print("\n=== TAREFA 3 — INFERÊNCIA AUTO-REGRESSIVA ===\n")

    BOS = 1
    EOS = 2

    seq = [BOS]

    for _ in range(30):  # limite de segurança
        token = generate_next_token(seq, encoder_out)
        seq.append(token)

        if token == EOS:
            break

    print("Sequência gerada:", seq)