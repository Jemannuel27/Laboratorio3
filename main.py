from mascara import testar_mascara
from cross_attention import testar_cross_attention
from inferencia import loop_inferencia
import numpy as np

if __name__ == "__main__":
    testar_mascara()
    testar_cross_attention()

    encoder_out = np.random.randn(1, 10, 512)
    loop_inferencia(encoder_out)