import numpy as np

def svd_2x2_singular_values(A: np.ndarray) -> tuple:
    """
    Compute SVD of a 2x2 matrix using one Jacobi rotation.
    
    Args:
        A: A 2x2 numpy array
    
    Returns:
        Tuple (U, S, Vt) where A ≈ U @ diag(S) @ Vt
        - U: 2x2 orthogonal matrix
        - S: length-2 array of singular values
        - Vt: 2x2 orthogonal matrix (transpose of V)
    """
    B = A.T@A 
    p = B[0,0]
    q = B[0,1]
    r = B[1,1]

    theta = 0.5*np.arctan2(2*q,p-r)
    c = np.cos(theta)
    s = np.sin(theta)
    V = np.array([
        [c,-s],
        [s,c]
    ])
    eigenvalues = np.diag(V.T @ B @ V)
    S = np.sqrt(np.maximum(eigenvalues,0))
    idx = np.argsort(S)[::-1]
    S = S[idx]
    V= V[:,idx]
    U=(A@V)/S 
    return U,S,V.T