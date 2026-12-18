import numpy as np

def elastic_net_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha1: float = 0.1,
    alpha2: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4,
) -> tuple:
    # Implement Elastic Net regression here
    m,n = X.shape
    w = np.zeros(n)
    b=0.0
    for _ in range(max_iter):
        y_pred = X@w + b
        error = y_pred - y
        dw = (X.T@error)/m
        dw+=alpha1*np.sign(w)
        dw+=2*alpha2*w
        db = np.mean(error)
        w_new = w - learning_rate*dw
        b_new = b - learning_rate*db
        if np.sum(np.abs(dw))<tol:
            break
        w = w_new
        b = b_new
    return w,b