import numpy as np
def sparse_window_attention(Q, K, V, window_size, scale_factor=None):
    seq_len, d_k = Q.shape

    if scale_factor is None:
        scale_factor = np.sqrt(d_k)

    output = np.zeros_like(V, dtype=float)

    for i in range(seq_len):

        start = max(0, i - window_size)
        end = min(seq_len, i + window_size + 1)

        k_window = K[start:end]
        v_window = V[start:end]

        scores = Q[i] @ k_window.T / scale_factor

        scores = scores - np.max(scores)
        weights = np.exp(scores)
        weights = weights / np.sum(weights)

        output[i] = weights @ v_window

    return output